"""
evaluate_landmark.py
--------------------
Compute landmark detection metrics on a held-out test set.

Metrics (matching 3DTeethLand / MICCAI 2024 challenge):
    MRE        — Mean Radial Error in mm (primary metric)
    SDR@1.5mm  — Success Detection Rate at 1.5 mm threshold
    SDR@2.0mm  — SDR at 2.0 mm  (secondary metric)
    SDR@2.5mm
    SDR@4.0mm
    detection_rate — fraction of GT landmarks detected at all

Results are broken down per landmark class (Mesial, Distal, Cusp, etc.)

Usage:
    python evaluate_landmark.py \
        --data-root  data/teeth3ds \
        --split-file splits/test.txt \
        --ckpt       checkpoints/landmark/best.pt \
        --out        results/landmark_eval.json

The script reads each scan's _kpt.json for GT landmarks, runs the model on
each tooth crop, and matches predictions to GT by class and FDI label.
"""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import List

import numpy as np
import torch

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))

from datasets.landmark_dataset import (
    _parse_obj_verts_normals,
    _fps_np,
    Z_SCORE_STD,
    LANDMARK_HEADS,
    _KPT_KEY_TO_HEAD,
)
from models.landmark_model import PointNet2LandmarkModel
from utils.postprocess import extract_landmarks
from utils.metrics import LandmarkMetrics


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(description="Evaluate Stage-2 landmark detection")
    p.add_argument("--data-root",  required=True,  help="Teeth3DS root directory")
    p.add_argument("--split-file", default=None,   help="Text file with test scan stems")
    p.add_argument("--ckpt",       required=True,  help="Landmark model checkpoint")
    p.add_argument("--npoints",    type=int, default=6_000)
    p.add_argument("--out",        default=None,   help="Save JSON results here")
    p.add_argument("--device",     default="cuda")
    return p.parse_args()


# ---------------------------------------------------------------------------
# GT landmark loader
# ---------------------------------------------------------------------------

def load_gt_landmarks(kpt_path: Path) -> List[dict]:
    """
    Parse a _kpt.json file into a flat list of
    {"fdi": int, "class": str, "xyz": [x, y, z]} dicts.
    """
    with open(kpt_path) as f:
        data = json.load(f)

    results = []
    for fdi_str, kpts in data.items():
        try:
            fdi = int(fdi_str)
        except ValueError:
            continue
        for kpt_key, raw in kpts.items():
            if kpt_key not in _KPT_KEY_TO_HEAD:
                continue
            # Determine class name
            if kpt_key in ("Mesial", "Distal"):
                cls_name = kpt_key
            else:
                cls_name = kpt_key   # FacialPoint, OuterPoint, InnerPoint, Cusp

            # May be single point or list of points
            if isinstance(raw[0], (int, float)):
                pts = [raw]
            else:
                pts = raw

            for pt in pts:
                results.append({"fdi": fdi, "class": cls_name, "xyz": pt})

    return results


# ---------------------------------------------------------------------------
# Per-tooth inference
# ---------------------------------------------------------------------------

def run_tooth(model, tooth_verts, tooth_normals, jaw_mean, fdi, npoints, device):
    N = len(tooth_verts)
    if N < 8:
        return []

    xyz_norm = (tooth_verts - jaw_mean) / Z_SCORE_STD

    if N > npoints:
        sel      = _fps_np(xyz_norm, npoints)
        xyz_norm = xyz_norm[sel]
        tn       = tooth_normals[sel]
    elif N < npoints:
        pad  = npoints - N
        idxp = np.random.choice(N, pad, replace=True)
        xyz_norm = np.vstack([xyz_norm, xyz_norm[idxp]])
        tn       = np.vstack([tooth_normals, tooth_normals[idxp]])
    else:
        tn = tooth_normals

    centroid     = xyz_norm.mean(axis=0)
    cent_offsets = xyz_norm - centroid
    features     = np.concatenate([tn, cent_offsets], axis=1).astype(np.float32)

    xyz_t  = torch.from_numpy(xyz_norm).unsqueeze(0).to(device)
    feat_t = torch.from_numpy(features).unsqueeze(0).to(device)

    model.eval()
    with torch.no_grad():
        preds = model(xyz_t, feat_t)

    return extract_landmarks(xyz_norm, preds, fdi, jaw_mean)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    args   = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # Load model
    model = PointNet2LandmarkModel(num_heads=5, in_channels=6, dropout=0.0).to(device)
    ckpt  = torch.load(args.ckpt, map_location=device)
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint: {args.ckpt}")

    # Collect scans
    root = Path(args.data_root)
    if args.split_file:
        stems = [s.strip() for s in Path(args.split_file).read_text().splitlines() if s.strip()]
    else:
        stems = [p.stem.replace("_kpt", "") for p in sorted(root.rglob("*_kpt.json"))]

    print(f"Test scans: {len(stems)}")

    # Per-class metrics accumulators
    overall_metrics  = LandmarkMetrics()
    per_class_errors = defaultdict(list)   # class_name → list of mm errors

    for stem in stems:
        pid      = stem.split("_")[0]
        obj_path = root / pid / f"{stem}.obj"
        ann_path = root / pid / f"{stem}.json"
        kpt_path = root / pid / f"{stem}_kpt.json"

        if not (obj_path.exists() and ann_path.exists() and kpt_path.exists()):
            continue

        # Parse scan
        verts, normals = _parse_obj_verts_normals(obj_path)
        jaw_mean       = verts.mean(axis=0)

        with open(ann_path) as f:
            ann = json.load(f)
        all_labels = np.array(ann.get("labels", [0] * len(verts)), dtype=np.int64)

        # GT landmarks
        gt_lms = load_gt_landmarks(kpt_path)

        # Predict per tooth
        pred_lms = []
        for fdi in np.unique(all_labels):
            if fdi == 0:
                continue
            mask     = all_labels == fdi
            tv, tn   = verts[mask], normals[mask]
            lms      = run_tooth(model, tv, tn, jaw_mean, int(fdi), args.npoints, device)
            pred_lms.extend(lms)

        overall_metrics.update(pred_lms, gt_lms)

        # Collect per-class errors
        from collections import defaultdict as dd
        def group(lms):
            g = dd(list)
            for lm in lms:
                g[(lm["class"], lm.get("fdi", -1))].append(np.array(lm["xyz"]))
            return g

        pred_g = group(pred_lms)
        gt_g   = group(gt_lms)
        for key, gt_pts in gt_g.items():
            cls_name = key[0]
            if key not in pred_g:
                continue
            pr_pts = pred_g[key]
            for gpt in gt_pts:
                dists = [np.linalg.norm(np.array(gpt) - np.array(p)) for p in pr_pts]
                per_class_errors[cls_name].append(min(dists))

        print(f"  {stem}: {len(pred_lms)} pred  {len(gt_lms)} GT", flush=True)

    # ----------------------------------------------------------------
    # Report
    # ----------------------------------------------------------------
    results = overall_metrics.compute()
    print("\n" + "="*60)
    print(f"  MRE:              {results['MRE']:.3f} mm")
    print(f"  SDR @ 1.5 mm:     {results.get('SDR@1.5', 0):.3f}")
    print(f"  SDR @ 2.0 mm:     {results.get('SDR@2.0', 0):.3f}")
    print(f"  SDR @ 2.5 mm:     {results.get('SDR@2.5', 0):.3f}")
    print(f"  SDR @ 4.0 mm:     {results.get('SDR@4.0', 0):.3f}")
    print(f"  Detection rate:   {results.get('detection_rate', 0):.3f}")
    print("="*60)

    print("\nPer-class breakdown:")
    all_cls_names = ["Mesial", "Distal", "FacialPoint", "OuterPoint", "InnerPoint", "Cusp"]
    per_class_results = {}
    for cls in all_cls_names:
        errs = per_class_errors.get(cls, [])
        if errs:
            errs_np = np.array(errs)
            mre  = float(errs_np.mean())
            sdr2 = float((errs_np <= 2.0).mean())
            per_class_results[cls] = {"MRE": mre, "SDR@2.0": sdr2, "n": len(errs)}
            print(f"  {cls:<14s}  MRE={mre:.3f}mm  SDR@2mm={sdr2:.3f}  (n={len(errs)})")
        else:
            per_class_results[cls] = {"MRE": None, "SDR@2.0": None, "n": 0}
            print(f"  {cls:<14s}  no predictions")

    if args.out:
        out_data = {**results, "per_class": per_class_results}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w") as f:
            json.dump(out_data, f, indent=2)
        print(f"\nResults saved to {args.out}")


if __name__ == "__main__":
    main()
