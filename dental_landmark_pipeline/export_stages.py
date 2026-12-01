"""
export_stages.py
----------------
Exports a visualisable PLY file for every major pipeline stage so you can
screenshot each one in MeshLab and assemble a pipeline architecture diagram.

Files written to <out_dir>/:

  stage1a_fps_sample.ply              — 24 000-point FPS sample, all grey
  stage1b_sem_on_sample.ply           — same 24k pts, coloured by FDI tooth type
  stage1c_fdi_full_mesh.ply           — full original mesh, FDI-coloured
  stage2_crop_fdi_XX.ply              — per-tooth 12k-pt KDTree crop (one per FDI)

  For the focus tooth (--focus-fdi N), four stage-3 files in pipeline order:
  stage3a_head_predictions_fdi_N.ply  — all 5 heads' vote clouds on crop surface
                                        each head in its own accent colour
  stage3b_candidates_fdi_N.ply        — orange = distance-filtered candidates, black = other
  stage3c_dbscan_fdi_N.ply            — cluster members highlighted, white spheres = centroids
  stage3d_tooth_landmarks_fdi_N.ply   — dark crop + coloured landmark spheres (all heads)

Usage:
    python export_stages.py <obj_path> <out_dir> [--focus-fdi N]

    --focus-fdi N   which FDI tooth to export candidate points for (default: first molar found)

Example:
    python export_stages.py data/teeth3ds_sample/01F4JV8X/01F4JV8X_upper.obj exports/stages/
"""

import sys
import os
import argparse
import numpy as np
import torch
from pathlib import Path
from typing import Optional

_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "stage1_segmentation"))
sys.path.insert(0, str(_ROOT / "stage2_landmarks"))
sys.path.insert(0, str(_ROOT / "extensions" / "tgnet_ops"))
sys.path.insert(0, str(_ROOT / "extensions" / "teethland_ops"))

import gen_utils as gu
from inference_pipeline import InferencePipeline
from pipeline.data_bridge import get_scale_factor
from pipeline.combined_pipeline import Z_SCORE_STD, LANDMARK_HEADS
from pipeline.landmark_postprocess import DIST_THRESH, CLUSTER_MAX_DIST, CLUSTER_MIN_PTS

from teethland import PointTensor
from teethland.models.landmarknet import LandmarkNet


# ---------------------------------------------------------------------------
# Colour palettes
# ---------------------------------------------------------------------------

# 17 visually distinct colours for FDI tooth types 1-16 (index 0 = gingiva grey)
_FDI_PALETTE = np.array([
    [160, 160, 160],  # 0  gingiva
    [214,  39,  40],  # 1
    [ 31, 119, 180],  # 2
    [ 44, 160,  44],  # 3
    [255, 127,  14],  # 4
    [148, 103, 189],  # 5
    [140,  86,  75],  # 6
    [227, 119, 194],  # 7
    [127, 127, 127],  # 8
    [ 23, 190, 207],  # 9
    [188, 189,  34],  # 10
    [255, 187,  20],  # 11
    [ 55, 126, 184],  # 12
    [ 77, 175,  74],  # 13
    [152,  78, 163],  # 14
    [255, 127,   0],  # 15
    [228,  26,  28],  # 16
], dtype=np.uint8)

_CANDIDATE_COLOUR = np.array([30, 100, 220], dtype=np.uint8)   # blue
_NON_CAND_COLOUR  = np.array([80,  80,  80], dtype=np.uint8)   # dark grey
_GINGIVA_COLOUR   = np.array([160, 160, 160], dtype=np.uint8)


def fdi_to_colour(fdi_label: int) -> np.ndarray:
    """Map FDI code (11-48) to a consistent RGB colour."""
    if fdi_label == 0:
        return _GINGIVA_COLOUR
    # Use the last digit (tooth position 1-8) as palette index
    pos = fdi_label % 10
    if pos == 0:
        pos = 8
    return _FDI_PALETTE[min(pos, 16)]


# ---------------------------------------------------------------------------
# PLY writer
# ---------------------------------------------------------------------------

def save_ply_points(path: str, xyz: np.ndarray, colours: np.ndarray) -> None:
    """Save a coloured point cloud as a binary PLY file."""
    n = xyz.shape[0]
    # Build a numpy structured array so numpy handles the mixed-type packing
    dt = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
    ])
    rec = np.empty(n, dtype=dt)
    rec["x"] = xyz[:, 0].astype(np.float32)
    rec["y"] = xyz[:, 1].astype(np.float32)
    rec["z"] = xyz[:, 2].astype(np.float32)
    col_u = colours.astype(np.uint8)
    rec["red"]   = col_u[:, 0]
    rec["green"] = col_u[:, 1]
    rec["blue"]  = col_u[:, 2]

    with open(path, "wb") as f:
        hdr = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {n}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n"
        )
        f.write(hdr.encode("ascii"))
        f.write(rec.tobytes())


# ---------------------------------------------------------------------------
# Stage helpers
# ---------------------------------------------------------------------------

def export_fps_sample(sampled_xyz_tgnet: np.ndarray, jaw_mean: np.ndarray,
                      scale_factor: float, min_y_c: float, out_path: str) -> None:
    """Stage 1a: export the 24k FPS sample in physical mm, all grey."""
    # Convert from TGNet norm space → mm
    mm = (sampled_xyz_tgnet + 0.8) * scale_factor + min_y_c + jaw_mean
    colours = np.full((mm.shape[0], 3), 200, dtype=np.uint8)  # light grey
    save_ply_points(out_path, mm, colours)
    print(f"  Stage 1a  FPS sample ({mm.shape[0]} pts) → {out_path}")


def export_sem_on_sample(sampled_xyz_tgnet: np.ndarray, sampled_fdi: np.ndarray,
                         jaw_mean: np.ndarray, scale_factor: float, min_y_c: float,
                         out_path: str) -> None:
    """Stage 1b: 24k sample coloured by FDI label (post-BDL, post-FDI-assignment)."""
    mm = (sampled_xyz_tgnet + 0.8) * scale_factor + min_y_c + jaw_mean
    colours = np.array([fdi_to_colour(int(l)) for l in sampled_fdi], dtype=np.uint8)
    save_ply_points(out_path, mm, colours)
    print(f"  Stage 1b  FDI-coloured sample ({mm.shape[0]} pts) → {out_path}")


def export_fdi_full_mesh(orig_xyz_mm: np.ndarray, full_fdi_labels: np.ndarray,
                         out_path: str) -> None:
    """Stage 1c: full original mesh vertex positions, FDI-coloured."""
    colours = np.array([fdi_to_colour(int(l)) for l in full_fdi_labels], dtype=np.uint8)
    save_ply_points(out_path, orig_xyz_mm, colours)
    print(f"  Stage 1c  FDI full mesh ({orig_xyz_mm.shape[0]} pts) → {out_path}")


def export_tooth_crops(orig_xyz_mm: np.ndarray, orig_normals: np.ndarray,
                       jaw_norm: np.ndarray, sampled_xyz: np.ndarray,
                       labels: np.ndarray, scale_factor: float, min_y_c: float,
                       crop_k: int, out_dir: str) -> dict:
    """Stage 2: export each per-tooth KDTree crop as PLY. Returns crop index map."""
    from sklearn.neighbors import KDTree
    norm_tree = KDTree(jaw_norm, leaf_size=16)
    unique_fdi = sorted(set(int(l) for l in labels if l != 0))
    crops = {}
    for fdi_label in unique_fdi:
        tooth_mask = labels == fdi_label
        if tooth_mask.sum() < 10:
            continue
        tooth_norm_xyz = sampled_xyz[tooth_mask]
        centroid_tgnet = tooth_norm_xyz.mean(axis=0)
        centroid_norm  = ((centroid_tgnet + 0.8) * scale_factor + min_y_c) / Z_SCORE_STD
        crop_idxs = norm_tree.query(centroid_norm[None], k=min(crop_k, len(jaw_norm)), return_distance=False)[0]

        crop_xyz_mm  = orig_xyz_mm[crop_idxs]
        crop_normals = orig_normals[crop_idxs]

        # Colour: target tooth = bright, surrounding context = muted
        crop_fdi_approx = labels[  # propagate label to crop via nearest sampled point
            norm_tree.query(jaw_norm[crop_idxs], k=1, return_distance=False).reshape(-1)
            if False else np.zeros(crop_idxs.shape[0], int)
        ]
        # Simple: just use two colours — tooth (centre half) vs context
        dists_to_centroid = np.linalg.norm(
            crop_xyz_mm - crop_xyz_mm.mean(axis=0), axis=1
        )
        median_d = np.median(dists_to_centroid)
        colour = fdi_to_colour(fdi_label)
        colours = np.where(
            (dists_to_centroid < median_d)[:, None],
            colour[None],
            np.array([[90, 90, 90]], dtype=np.uint8),
        ).astype(np.uint8)

        out_path = str(Path(out_dir) / f"stage2_crop_fdi_{fdi_label:02d}.ply")
        save_ply_points(out_path, crop_xyz_mm, colours)
        crops[fdi_label] = {
            "idxs": crop_idxs,
            "centroid_norm": centroid_norm,
            "xyz_mm": crop_xyz_mm,
            "normals": crop_normals,
        }
    print(f"  Stage 2   {len(crops)} tooth crops → {out_dir}/stage2_crop_fdi_XX.ply")
    return crops


# Per-head accent colours (vivid, distinct)
_HEAD_COLOURS = {
    "MesialDistal": np.array([0,   220, 220], dtype=np.uint8),   # cyan
    "FacialPoint":  np.array([220,  50, 220], dtype=np.uint8),   # magenta
    "OuterPoint":   np.array([ 50, 210,  50], dtype=np.uint8),   # green
    "InnerPoint":   np.array([240, 220,   0], dtype=np.uint8),   # yellow
    "Cusp":         np.array([255, 120,   0], dtype=np.uint8),   # orange
}
_DARK_BG = np.array([12, 12, 12], dtype=np.uint8)   # near-black background


def _sphere_marker(centre_mm: np.ndarray, radius: float = 0.4, n_pts: int = 80) -> np.ndarray:
    """Return n_pts points uniformly distributed inside a sphere, in mm."""
    rng = np.random.default_rng(seed=42)
    # Rejection sample uniform points in unit cube, keep those inside unit sphere
    pts = []
    while len(pts) < n_pts:
        batch = rng.uniform(-1, 1, size=(n_pts * 4, 3))
        batch = batch[np.linalg.norm(batch, axis=1) <= 1.0]
        pts.extend(batch.tolist())
    pts = np.array(pts[:n_pts]) * radius + centre_mm
    return pts.astype(np.float32)


def _lerp_colour(c_bright: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Interpolate between c_bright (t=0) and near-black (t=1). t shape (N,).
    c_bright can be (3,) for a single colour or (N, 3) for per-point colours."""
    bg = _DARK_BG.astype(np.float32)
    bright = c_bright.astype(np.float32)
    if bright.ndim == 1:
        bright = bright[None]   # (1, 3) — broadcasts with (N, 1)
    out = bright * (1 - t[:, None]) + bg[None] * t[:, None]
    return np.clip(out, 0, 255).astype(np.uint8)


def export_landmark_stages(crop_info: dict, fdi_label: int,
                           landmark_model: LandmarkNet, device: str,
                           jaw_mean: np.ndarray, out_dir: str) -> None:
    """
    Run LandmarkNet on one tooth crop and export four files in pipeline order:

      stage3a_head_predictions_fdi_N.ply
          Crop surface coloured by which head "owns" each point (lowest predicted
          distance wins). Each head has its own accent colour so you can see the
          five landmark-class regions simultaneously. Vote clouds shown as lighter
          tints of the same accent colour.

      stage3b_candidates_fdi_N.ply
          Orange = distance-filtered candidates (< 2.1 mm predicted distance),
          near-black = all other crop points.

      stage3c_dbscan_fdi_N.ply
          Dark surface + DBSCAN cluster members in bright accent colour +
          white sphere markers at the final cluster centroids.

      stage3d_tooth_landmarks_fdi_N.ply
          Dark crop surface + coloured sphere markers for every detected landmark
          (one accent colour per landmark class).
    """
    from teethland import PointTensor as _PT
    from pipeline.landmark_postprocess import extract_landmarks

    crop_xyz_mm   = crop_info["xyz_mm"]
    crop_normals  = crop_info["normals"]
    centroid_norm = crop_info["centroid_norm"]
    N = crop_xyz_mm.shape[0]

    crop_xyz_norm = (crop_xyz_mm - jaw_mean) / Z_SCORE_STD
    cent_offsets  = crop_xyz_norm - centroid_norm

    crop_xyz_t  = torch.from_numpy(crop_xyz_norm).float().to(device)
    crop_norm_t = torch.from_numpy(crop_normals).float().to(device)
    cent_off_t  = torch.from_numpy(cent_offsets).float().to(device)
    features    = torch.cat([crop_xyz_t, crop_norm_t, cent_off_t], dim=1)

    pt = _PT(
        coordinates=crop_xyz_t,
        features=features,
        batch_counts=torch.tensor([N], device=device),
    )

    with torch.no_grad():
        _, *lm_heads = landmark_model(pt)

    # Pre-compute per-head arrays
    head_dists   = []
    head_offsets = []
    head_results = []
    for head_name, head_out in zip(LANDMARK_HEADS, lm_heads):
        d = head_out.F[:, 0].cpu().numpy()
        o = head_out.F[:, 1:].cpu().numpy()
        head_dists.append(d)
        head_offsets.append(o)
        head_results.append(extract_landmarks(head_out, head_name=head_name) if (d < DIST_THRESH).sum() >= 5 else None)

    # ------------------------------------------------------------------ 3a --
    # Head predictions: colour each surface point by the head with lowest dist
    # + vote cloud for each head in a lighter tint of its accent colour
    best_head_idx = np.argmin(np.stack(head_dists, axis=1), axis=1)  # (N,)
    surf_colours_3a = np.array([_HEAD_COLOURS[LANDMARK_HEADS[i]] for i in best_head_idx],
                                dtype=np.uint8)
    # Dim points that are far from ALL landmarks
    min_dist = np.min(np.stack(head_dists, axis=1), axis=1)
    t_all = np.clip(min_dist / DIST_THRESH, 0.0, 1.0)
    surf_colours_3a = _lerp_colour(surf_colours_3a, t_all)  # fade far points to black

    extra_xyz_3a, extra_col_3a = [], []
    for head_name, dists, offsets in zip(LANDMARK_HEADS, head_dists, head_offsets):
        cand_mask = dists < DIST_THRESH
        if cand_mask.sum() < 5:
            continue
        vote_norm = crop_xyz_norm[cand_mask] + offsets[cand_mask]
        vote_mm   = vote_norm * Z_SCORE_STD + jaw_mean
        accent    = _HEAD_COLOURS[head_name]
        tint      = np.clip(accent.astype(np.float32) * 0.55, 0, 255).astype(np.uint8)
        extra_xyz_3a.append(vote_mm)
        extra_col_3a.append(np.tile(tint, (vote_mm.shape[0], 1)))

    xyz_3a = np.vstack([crop_xyz_mm] + extra_xyz_3a) if extra_xyz_3a else crop_xyz_mm
    col_3a = np.vstack([surf_colours_3a] + extra_col_3a) if extra_col_3a else surf_colours_3a
    p = str(Path(out_dir) / f"stage3a_head_predictions_fdi_{fdi_label:02d}.ply")
    save_ply_points(p, xyz_3a, col_3a)
    print(f"  Stage 3a  head predictions FDI {fdi_label:02d} → {p}")

    # ------------------------------------------------------------------ 3b --
    # Candidate extraction: orange = any head candidate, near-black = other
    is_candidate = np.zeros(N, dtype=bool)
    for d in head_dists:
        is_candidate |= (d < DIST_THRESH)
    orange = np.array([255, 140, 0], dtype=np.uint8)
    col_3b = np.where(is_candidate[:, None], orange[None], _DARK_BG[None]).astype(np.uint8)
    p = str(Path(out_dir) / f"stage3b_candidates_fdi_{fdi_label:02d}.ply")
    save_ply_points(p, crop_xyz_mm, col_3b)
    print(f"  Stage 3b  candidates FDI {fdi_label:02d}  "
          f"({is_candidate.sum()}/{N} candidates) → {p}")

    # ------------------------------------------------------------------ 3c --
    # DBSCAN: cluster members in accent colour, non-cluster dark, centroids as white spheres
    cluster_member = np.zeros(N, dtype=bool)
    head_of_point  = np.full(N, -1, dtype=int)   # which head owns each clustered point

    extra_xyz_3c, extra_col_3c = [], []
    for hi, (head_name, dists, result) in enumerate(
            zip(LANDMARK_HEADS, head_dists, head_results)):
        if result is None:
            continue
        cand_mask = dists < DIST_THRESH
        # Mark candidate points that belong to this head's cluster as cluster members
        # (approximation: all candidates for a head that produced a result are "in cluster")
        cluster_member |= cand_mask
        head_of_point[cand_mask] = hi

        # White sphere at each detected centroid
        lm_mm = result.C.cpu().numpy() * Z_SCORE_STD + jaw_mean
        for lm_pos in lm_mm:
            sphere = _sphere_marker(lm_pos, radius=0.5, n_pts=100)
            extra_xyz_3c.append(sphere)
            extra_col_3c.append(np.full((sphere.shape[0], 3), 255, dtype=np.uint8))

    col_3c = np.full((N, 3), 18, dtype=np.uint8)   # very dark surface
    for i in range(N):
        if cluster_member[i] and head_of_point[i] >= 0:
            col_3c[i] = _HEAD_COLOURS[LANDMARK_HEADS[head_of_point[i]]]

    xyz_3c = np.vstack([crop_xyz_mm] + extra_xyz_3c) if extra_xyz_3c else crop_xyz_mm
    col_3c_full = np.vstack([col_3c] + extra_col_3c) if extra_col_3c else col_3c
    p = str(Path(out_dir) / f"stage3c_dbscan_fdi_{fdi_label:02d}.ply")
    save_ply_points(p, xyz_3c, col_3c_full)
    n_lm = sum(r.C.shape[0] for r in head_results if r is not None)
    print(f"  Stage 3c  DBSCAN FDI {fdi_label:02d}  ({n_lm} landmarks detected) → {p}")

    # ------------------------------------------------------------------ 3d --
    # All landmarks on one tooth: dark surface + coloured sphere per detected landmark
    surf_dark = np.full((N, 3), 30, dtype=np.uint8)
    extra_xyz_3d, extra_col_3d = [], []
    for head_name, result in zip(LANDMARK_HEADS, head_results):
        if result is None:
            continue
        accent = _HEAD_COLOURS[head_name]
        lm_mm  = result.C.cpu().numpy() * Z_SCORE_STD + jaw_mean
        for lm_pos in lm_mm:
            sphere = _sphere_marker(lm_pos, radius=0.5, n_pts=120)
            extra_xyz_3d.append(sphere)
            extra_col_3d.append(np.tile(accent, (sphere.shape[0], 1)))

    xyz_3d = np.vstack([crop_xyz_mm] + extra_xyz_3d) if extra_xyz_3d else crop_xyz_mm
    col_3d = np.vstack([surf_dark] + extra_col_3d) if extra_col_3d else surf_dark
    p = str(Path(out_dir) / f"stage3d_tooth_landmarks_fdi_{fdi_label:02d}.ply")
    save_ply_points(p, xyz_3d, col_3d)
    print(f"  Stage 3d  tooth landmarks FDI {fdi_label:02d} → {p}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description="Export all pipeline stage visualisations")
    p.add_argument("scan",    type=Path)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--fps-ckpt", type=Path,
                   default=Path("checkpoints/CGIP_TGN_checkpoints/ckpts(new)/tgnet_fps.h5"))
    p.add_argument("--bdl-ckpt", type=Path,
                   default=Path("checkpoints/CGIP_TGN_checkpoints/ckpts(new)/tgnet_bdl.h5"))
    p.add_argument("--lm-ckpt", type=Path,
                   default=Path("checkpoints/Teethland-checkpoints/landmarks_full.ckpt"))
    p.add_argument("--crop-k",    type=int,   default=12_000)
    p.add_argument("--device",    default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--focus-fdi", type=int,   default=None,
                   help="FDI tooth to export landmark candidates for (default: first molar)")
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    obj_path = str(args.scan)

    print("Loading models...")
    seg = InferencePipeline(fps_ckpt=str(args.fps_ckpt),
                            bdl_ckpt=str(args.bdl_ckpt),
                            device=args.device)

    _ckpt = torch.load(str(args.lm_ckpt), weights_only=False,
                       map_location=args.device)
    lm_model = LandmarkNet(
        lr=0.0006, weight_decay=0.0001, epochs=500, warmup_epochs=5,
        dbscan_cfg={'max_neighbor_dist': CLUSTER_MAX_DIST,
                    'min_points': CLUSTER_MIN_PTS,
                    'weighted_cluster': True, 'weighted_average': True},
        in_channels=9, channels_list=[48, 96, 192, 256],
        out_channels=[1, 4, 4, 4, 4, 4],
        depths=[3, 9, 3], heads_list=[6, 12, 24],
        window_sizes=[0.1, 0.2, 0.4],
        point_embedding={'use': True, 'kpconv_point_influence': 0.02,
                         'kpconv_ball_radius': 0.05},
        stratified_union=False, downsample_ratio=0.26,
        max_drop_path_prob=0.3, stratified_downsample_ratio=0.26,
        crpe_bins=80, transformer_lr_ratio=0.1,
    )
    lm_model.load_state_dict(_ckpt['state_dict'])
    lm_model.eval().to(args.device)
    print("Models loaded.\n")

    # --- Load original mesh ---
    original_verts = gu.read_txt_obj_ls(obj_path, ret_mesh=False, use_tri_mesh=False)[0]
    orig_xyz_mm  = original_verts[:, :3]
    orig_normals = original_verts[:, 3:]
    scale_factor = get_scale_factor(orig_xyz_mm)
    jaw_mean     = orig_xyz_mm.mean(axis=0)
    jaw_norm     = (orig_xyz_mm - jaw_mean) / Z_SCORE_STD
    min_y_c      = float(orig_xyz_mm[:, 1].min()) - float(jaw_mean[1])

    # --- Run Stage 1 ---
    print("Running Stage 1 (TGNet)...")
    seg_result  = seg.run(obj_path)
    jaw         = seg_result["jaw"]
    sampled_xyz = seg_result["sampled_xyz"]      # (24000, 3) TGNet norm space
    sampled_fdi = np.array(seg_result["sampled_sem_labels"])  # (24000,) FDI
    full_fdi    = np.array(seg_result["labels"])              # (V,) FDI per orig vertex
    print(f"  Jaw: {jaw} | teeth detected: "
          f"{sorted(set(int(l) for l in sampled_fdi if l != 0))}\n")

    out = str(args.out_dir)

    print("Exporting Stage 1 visualisations...")
    export_fps_sample(sampled_xyz, jaw_mean, scale_factor, min_y_c,
                      f"{out}/stage1a_fps_sample.ply")
    export_sem_on_sample(sampled_xyz, sampled_fdi, jaw_mean, scale_factor, min_y_c,
                         f"{out}/stage1b_sem_on_sample.ply")
    export_fdi_full_mesh(orig_xyz_mm, full_fdi,
                         f"{out}/stage1c_fdi_full_mesh.ply")

    print("\nExporting Stage 2 tooth crops...")
    crops = export_tooth_crops(
        orig_xyz_mm, orig_normals, jaw_norm, sampled_xyz, sampled_fdi,
        scale_factor, min_y_c, args.crop_k, out,
    )

    # Pick focus FDI: prefer first molar (FDI x6), else first available
    focus_fdi = args.focus_fdi
    if focus_fdi is None:
        molars = [f for f in crops if f % 10 == 6]
        focus_fdi = molars[0] if molars else list(crops.keys())[0]

    if focus_fdi in crops:
        print(f"\nExporting Stage 3 visualisations for FDI {focus_fdi}...")
        export_landmark_stages(
            crops[focus_fdi], focus_fdi, lm_model, args.device,
            jaw_mean, out,
        )
    else:
        print(f"  [SKIP] FDI {focus_fdi} not found in segmentation result.")

    print(f"\nDone. All files written to: {args.out_dir}/")
    fdi_s = f"{focus_fdi:02d}"
    print("\nSuggested MeshLab viewing order for diagram:")
    print(f"  1. stage1a_fps_sample.ply                  → 24k grey dots  (FPS output)")
    print(f"  2. stage1b_sem_on_sample.ply               → FDI-coloured 24k sample")
    print(f"  3. stage1c_fdi_full_mesh.ply               → full-res FDI mesh")
    print(f"  4. stage2_crop_fdi_{fdi_s}.ply              → isolated tooth crop")
    print(f"  5. stage3a_head_predictions_fdi_{fdi_s}.ply → 5 heads' vote regions on crop surface")
    print(f"  6. stage3b_candidates_fdi_{fdi_s}.ply       → orange candidates, black others")
    print(f"  7. stage3c_dbscan_fdi_{fdi_s}.ply           → cluster members + white centroid spheres")
    print(f"  8. stage3d_tooth_landmarks_fdi_{fdi_s}.ply  → dark crop + all landmarks as coloured spheres")
    print(f"  9. (final output) stem_colored.ply from run_pipeline.py")


if __name__ == "__main__":
    main()
