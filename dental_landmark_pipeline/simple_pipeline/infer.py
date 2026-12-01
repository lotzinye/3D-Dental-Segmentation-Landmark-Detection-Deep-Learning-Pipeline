"""
infer.py
--------
End-to-end inference: OBJ scan → per-vertex FDI labels → landmarks JSON.

Pipeline:
  1. Load OBJ and subsample to npoints (Stage-1 input)
  2. Run PointNet2SegModel → per-point FDI labels
  3. For each unique FDI tooth:
       a. Extract tooth vertices
       b. FPS-subsample to lm_npoints (Stage-2 input)
       c. Build features (normals + centroid offsets)
       d. Run PointNet2LandmarkModel → per-head dense predictions
       e. Post-process (DBSCAN) → discrete landmark positions
  4. Write results to JSON (compatible with visualize_scan.py)

Usage:
    python infer.py \
        --obj        data/teeth3ds/01F4JV8X/01F4JV8X_upper.obj \
        --seg-ckpt   checkpoints/seg/best.pt \
        --lm-ckpt    checkpoints/landmark/best.pt \
        --out        results/01F4JV8X_upper_landmarks.json
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from datasets.seg_dataset import _parse_obj, _fps_np as fps_np, _fdi_to_class
from datasets.landmark_dataset import (
    _parse_obj_verts_normals,
    _fps_np as fps_np_lm,
    Z_SCORE_STD,
)
from models.seg_model import PointNet2SegModel
from models.landmark_model import PointNet2LandmarkModel, LANDMARK_HEADS
from utils.postprocess import extract_landmarks


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Simple pipeline end-to-end inference")
    p.add_argument("--obj",       required=True, help="Input .obj file")
    p.add_argument("--seg-ckpt",  required=True, help="Stage-1 segmentation checkpoint")
    p.add_argument("--lm-ckpt",   required=True, help="Stage-2 landmark checkpoint")
    p.add_argument("--out",       default=None,  help="Output JSON path (default: next to OBJ)")
    p.add_argument("--seg-npts",  type=int, default=10_000, help="Stage-1 FPS points")
    p.add_argument("--lm-npts",   type=int, default=6_000,  help="Stage-2 FPS points per tooth")
    p.add_argument("--device",    default="cuda", help="cuda or cpu")
    p.add_argument("--jaw",       choices=["upper", "lower"], default=None,
                   help="Jaw (default: read 'upper'/'lower' from the filename)")
    p.add_argument("--min-tooth-verts", type=int, default=50,
                   help="Skip teeth with fewer than this many vertices")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Stage-1 helpers
# ---------------------------------------------------------------------------

def run_segmentation(model, verts, normals, npoints, device):
    """
    Run seg model on a single scan.

    Returns:
        labels: (N_orig,) int64 numpy array — FDI class index (0–16)
    """
    N = len(verts)
    if N > npoints:
        idx = fps_np(verts, npoints)
    else:
        idx = np.arange(N)

    sub_xyz  = verts[idx]
    sub_norm = normals[idx]

    # Normalise (match TeethSegDataset)
    mean  = sub_xyz.mean(axis=0)
    xyz_c = sub_xyz - mean
    scale = np.abs(xyz_c).max() + 1e-6
    xyz_c /= scale

    xyz_t = torch.from_numpy(xyz_c).unsqueeze(0).to(device)   # (1, n, 3)
    nrm_t = torch.from_numpy(sub_norm).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        logits = model(xyz_t, nrm_t)                           # (1, 17, n)
    pred_cls = logits[0].argmax(dim=0).cpu().numpy()           # (n,) 0–16

    # Map compact class back to FDI (approximate reverse)
    # For inference we only need which vertices belong to which tooth
    return idx, pred_cls


# ---------------------------------------------------------------------------
# Stage-2 helpers
# ---------------------------------------------------------------------------

def run_landmark(model, tooth_verts, tooth_normals, jaw_mean, fdi, npoints, device):
    """
    Run landmark model on a single tooth crop.

    Returns:
        list of {"fdi", "class", "xyz"} dicts in mm
    """
    N = len(tooth_verts)
    if N < 8:
        return []

    xyz_norm = (tooth_verts - jaw_mean) / Z_SCORE_STD

    if N > npoints:
        sel       = fps_np_lm(xyz_norm, npoints)
        xyz_norm  = xyz_norm[sel]
        tn        = tooth_normals[sel]
    elif N < npoints:
        pad       = npoints - N
        idx_p     = np.random.choice(N, pad, replace=True)
        xyz_norm  = np.vstack([xyz_norm, xyz_norm[idx_p]])
        tn        = np.vstack([tooth_normals, tooth_normals[idx_p]])
    else:
        tn = tooth_normals

    centroid     = xyz_norm.mean(axis=0)
    cent_offsets = xyz_norm - centroid
    features     = np.concatenate([tn, cent_offsets], axis=1).astype(np.float32)

    xyz_t  = torch.from_numpy(xyz_norm).unsqueeze(0).to(device)
    feat_t = torch.from_numpy(features).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        preds = model(xyz_t, feat_t)   # list of 5 × (1, 4, N)

    landmarks = extract_landmarks(xyz_norm, preds, fdi, jaw_mean)
    return landmarks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

DISCLAIMER = "Research and educational use only. Not for clinical diagnosis."


def cls_to_fdi(cls_idx: int, jaw: str) -> int:
    """Inverse of seg_dataset._FDI_TO_IDX: class 1-8 -> quadrant 1/3, 9-16 -> quadrant 2/4."""
    if cls_idx == 0:
        return 0
    q = (1 if cls_idx <= 8 else 2) + (2 if jaw == "lower" else 0)
    return q * 10 + (cls_idx - 1) % 8 + 1


def load_models(seg_ckpt, lm_ckpt, device):
    """Load both checkpoints (paths) in eval mode."""
    def _load(model, path):
        state = torch.load(path, map_location=device, weights_only=True)["model"]
        model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in state.items()})  # torch.compile prefix
        return model.to(device).eval()
    return (_load(PointNet2SegModel(num_classes=17, in_channels=3, dropout=0.0), seg_ckpt),
            _load(PointNet2LandmarkModel(num_heads=5, in_channels=6, dropout=0.0), lm_ckpt))


def predict(obj_path, jaw, seg_model, lm_model, device,
            seg_npts=10_000, lm_npts=6_000, min_tooth_verts=50) -> dict:
    """OBJ scan -> per-vertex FDI labels + landmarks (mm)."""
    if jaw not in ("upper", "lower"):
        raise ValueError("jaw must be 'upper' or 'lower'")
    t0 = time.perf_counter()
    verts, normals = _parse_obj_verts_normals(Path(obj_path))
    if len(verts) == 0:
        raise ValueError("no vertices in OBJ")
    jaw_mean = verts.mean(axis=0)

    # Stage 1 on a subsample, then every vertex takes its nearest sampled point's class
    seg_idx, seg_cls = run_segmentation(seg_model, verts, normals, seg_npts, device)
    vert_cls = seg_cls[cKDTree(verts[seg_idx]).query(verts)[1]]

    # Stage 2 per tooth
    landmarks = []
    for cls_idx in sorted(set(vert_cls.tolist()) - {0}):
        vi = np.flatnonzero(vert_cls == cls_idx)
        if len(vi) < min_tooth_verts:
            continue
        landmarks += run_landmark(lm_model, verts[vi], normals[vi], jaw_mean,
                                  cls_to_fdi(cls_idx, jaw), lm_npts, device)

    return {
        "jaw": jaw,
        "labels": [cls_to_fdi(int(c), jaw) for c in vert_cls],
        "landmarks": landmarks,
        "inference_seconds": round(time.perf_counter() - t0, 3),
        "disclaimer": DISCLAIMER,
    }


def main():
    args   = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    obj_path = Path(args.obj)
    jaw = args.jaw or next((j for j in ("upper", "lower") if j in obj_path.stem.lower()), None)
    if jaw is None:
        sys.exit("Pass --jaw upper|lower (not found in filename)")
    out_path = Path(args.out) if args.out else obj_path.with_name(
        obj_path.stem + "_landmarks_simple.json"
    )
    print(f"Device: {device}")

    seg_model, lm_model = load_models(args.seg_ckpt, args.lm_ckpt, device)
    result = predict(obj_path, jaw, seg_model, lm_model, device,
                     args.seg_npts, args.lm_npts, args.min_tooth_verts)

    # Landmark list only, same format visualize_scan.py reads
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(result["landmarks"], f, indent=2)
    print(f"{len(result['labels']):,} vertices, {len(set(result['labels'])) - 1} teeth, "
          f"{len(result['landmarks'])} landmarks in {result['inference_seconds']} s -> {out_path}")


if __name__ == "__main__":
    main()
