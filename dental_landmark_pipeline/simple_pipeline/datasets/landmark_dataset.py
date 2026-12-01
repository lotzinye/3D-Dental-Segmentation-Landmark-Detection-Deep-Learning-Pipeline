"""
landmark_dataset.py
-------------------
PyTorch Dataset for Stage-2 landmark detection training.

Expected directory layout:
    root/
      {PATIENT_ID}/
        {PATIENT_ID}_{jaw}.obj         — mesh
        {PATIENT_ID}_{jaw}.json        — per-vertex FDI labels
        {PATIENT_ID}_{jaw}_kpt.json    — landmark annotations

kpt.json format (3DTeethLand):
    {
      "11": {
        "Mesial":    [x, y, z],
        "Distal":    [x, y, z],
        "Cusp":      [[x,y,z], ...],
        "InnerPoint": [x, y, z],
        "OuterPoint": [x, y, z],
        "FacialPoint": [x, y, z]
      },
      "12": { ... },
      ...
    }

For each tooth the dataset:
  1. Extracts the tooth's vertices from the full scan (by FDI label).
  2. Normalises to z-score space (÷ 17.3281 mm, mean-centred per scan).
  3. Subsamples to `npoints` via random (fast) or FPS (quality).
  4. Builds per-point ground-truth distance + offset for each landmark class.
  5. Returns (xyz_norm, features, dist_targets, offset_targets).

Features (6 channels): [normals (3), centroid_offsets (3)]

GT per class:
  dist_target:   (N,)  float32 — Euclidean distance to nearest landmark,
                                  clamped at MAX_DIST
  offset_target: (N,3) float32 — vector towards nearest landmark

Speed modes
-----------
  preload=True (default): parse every OBJ/JSON/kpt file once at __init__ and
      keep (verts, normals, all_labels, kpt_data) in RAM per unique scan.
      Multiple samples (one per tooth) share the same cached scan data.
  sampling="random" (default): O(1) random choice instead of O(N·n) FPS.
"""

import json
import random
from pathlib import Path
from typing import Optional, List

import numpy as np
import torch
from torch.utils.data import Dataset


def _random_sample_idx(n_total: int, n_want: int) -> np.ndarray:
    """O(1) random subsampling."""
    if n_want >= n_total:
        return np.arange(n_total)
    return np.random.choice(n_total, n_want, replace=False)

Z_SCORE_STD = 17.3281    # mm — same constant as the main pipeline
MAX_DIST    = 0.20       # normalised space — points farther than this are masked

# Landmark class names in head order  (must match landmark_model.py)
LANDMARK_HEADS = ["MesialDistal", "FacialPoint", "OuterPoint", "InnerPoint", "Cusp"]

# kpt.json key → head index
_KPT_KEY_TO_HEAD = {
    "Mesial":      0,
    "Distal":      0,
    "FacialPoint": 1,
    "OuterPoint":  2,
    "InnerPoint":  3,
    "Cusp":        4,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

from datasets.seg_dataset import _parse_obj as _parse_obj_verts_normals  # one parser, face-derived normals


def _find_kpt(stem: str, *dirs: Path) -> Optional[Path]:
    """3DTeethLand ships '{stem}__kpt.json' (double underscore); also accept '_kpt'."""
    for d in dirs:
        for name in (f"{stem}__kpt.json", f"{stem}_kpt.json"):
            if (d / name).exists():
                return d / name
    return None


def _kpts_by_tooth(kpt_data: dict, verts: np.ndarray, labels: np.ndarray) -> dict:
    """
    Normalise a kpt file to {"<fdi>": {"<class>": [[x,y,z], ...]}}.

    3DTeethLand format is {"objects": [{"class": ..., "coord": [x,y,z]}, ...]} with no
    tooth id, so each landmark goes to the tooth owning its nearest tooth vertex.
    Files already keyed by FDI are returned unchanged.
    """
    if "objects" not in kpt_data:
        return kpt_data
    from scipy.spatial import cKDTree
    tooth = labels > 0
    if not tooth.any():
        return {}
    tree = cKDTree(verts[tooth])
    tooth_labels = labels[tooth]
    out: dict = {}
    for obj in kpt_data["objects"]:
        fdi = int(tooth_labels[tree.query(obj["coord"])[1]])
        out.setdefault(str(fdi), {}).setdefault(obj["class"], []).append(obj["coord"])
    return out


def _fps_np(xyz: np.ndarray, n: int) -> np.ndarray:
    N = len(xyz)
    if n >= N:
        return np.arange(N)
    sel  = [random.randint(0, N - 1)]
    dist = np.full(N, np.inf)
    for _ in range(n - 1):
        d    = np.sum((xyz - xyz[sel[-1]]) ** 2, axis=1)
        dist = np.minimum(dist, d)
        sel.append(int(np.argmax(dist)))
    return np.array(sel, dtype=np.int64)


def _build_gt(
    xyz_norm: np.ndarray,
    landmarks_mm: List[np.ndarray],
    jaw_mean: np.ndarray,
) -> tuple:
    """
    For a set of landmark positions (in mm), compute per-point GT.

    Args:
        xyz_norm:     (N, 3)  — points in z-score normalised space
        landmarks_mm: list of (3,) arrays in millimetres
        jaw_mean:     (3,) — per-scan mean, needed to convert mm → norm

    Returns:
        dist:   (N,)   float32 — clamped distance in normalised space
        offset: (N, 3) float32 — vector from point to nearest landmark
    """
    if not landmarks_mm:
        return (
            np.full(len(xyz_norm), MAX_DIST, dtype=np.float32),
            np.zeros((len(xyz_norm), 3), dtype=np.float32),
        )

    lm_norm = np.array(
        [(lm - jaw_mean) / Z_SCORE_STD for lm in landmarks_mm], dtype=np.float32
    )  # (K, 3)

    # (N, K) distances; pick nearest
    diff = xyz_norm[:, None, :] - lm_norm[None, :, :]  # (N, K, 3)
    d    = np.linalg.norm(diff, axis=2)                 # (N, K)
    nearest = d.argmin(axis=1)                          # (N,)
    min_d   = d[np.arange(len(xyz_norm)), nearest]      # (N,)
    min_off = diff[np.arange(len(xyz_norm)), nearest]   # (N, 3)

    dist   = np.clip(min_d, 0, MAX_DIST).astype(np.float32)
    offset = (-min_off).astype(np.float32)   # vector towards landmark
    return dist, offset


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TeethLandmarkDataset(Dataset):
    """
    Per-tooth landmark detection dataset.

    Each __getitem__ returns data for one (scan, tooth) pair.

    Args:
        root:       Teeth3DS root directory (must contain _kpt.json files)
        split_file: text file with one scan stem per line; None → all scans
        npoints:    points per tooth crop (default 3 000)
        augment:    random rotation/jitter during training
        preload:    if True (default), cache (verts, normals, labels, kpts)
                    per scan at __init__ to avoid re-reading each epoch.
        sampling:   "random" (default, O(1)) or "fps" (O(N·n), eval only).
    """

    def __init__(
        self,
        root: str,
        split_file: Optional[str] = None,
        npoints: int = 3_000,
        augment: bool = True,
        preload: bool = True,
        sampling: str = "random",
        kpt_root: Optional[str] = None,
    ):
        self.npoints  = npoints
        self.augment  = augment
        self.sampling = sampling
        root = Path(root)
        kpt_root = Path(kpt_root) if kpt_root else root

        # ----------------------------------------------------------------
        # Collect scan stems
        # ----------------------------------------------------------------
        if split_file:
            stems = [l.strip() for l in Path(split_file).read_text().splitlines() if l.strip()]
        else:
            stems = sorted({p.name.split("_kpt.json")[0].rstrip("_") for p in kpt_root.rglob("*_kpt.json")})

        # ----------------------------------------------------------------
        # Build per-tooth sample list
        # Each entry: (obj, ann, kpt, fdi_label)
        # ----------------------------------------------------------------
        self.samples: List[tuple] = []
        self._kpt_by_tooth: dict = {}   # str(kpt) -> {fdi: {class: [coords]}}
        parsed: dict = {}               # str(obj) -> (verts, normals), reused by preload
        for stem in stems:
            pid = stem.split("_")[0]
            obj = root / pid / f"{stem}.obj"
            ann = root / pid / f"{stem}.json"
            kpt = _find_kpt(stem, kpt_root / pid, root / pid)
            if not (obj.exists() and ann.exists() and kpt is not None):
                continue
            with open(kpt) as f:
                kpt_data = json.load(f)
            if "objects" in kpt_data:  # needs the mesh + labels to know which tooth owns each point
                parsed[str(obj)] = _parse_obj_verts_normals(obj)
                verts = parsed[str(obj)][0]
                with open(ann) as f:
                    labels = np.array(json.load(f)["labels"], dtype=np.int64)
                kpt_data = _kpts_by_tooth(kpt_data, verts, labels)
            self._kpt_by_tooth[str(kpt)] = kpt_data
            for fdi_str in kpt_data:
                try:
                    fdi = int(fdi_str)
                except ValueError:
                    continue
                self.samples.append((obj, ann, kpt, fdi))

        if not self.samples:
            raise FileNotFoundError(
                f"No valid (OBJ + JSON + kpt.json) triplets found under {root}"
            )

        # ----------------------------------------------------------------
        # Optional in-memory scan cache (keyed by obj_path string)
        # ----------------------------------------------------------------
        self._scan_cache = None   # dict: str(obj) -> (verts, normals)
        self._label_cache = None  # dict: str(ann) -> all_labels
        self._kpt_cache = None    # dict: str(kpt) -> kpt_data dict
        if preload:
            unique_obj = {str(s[0]) for s in self.samples}
            unique_ann = {str(s[1]) for s in self.samples}
            unique_kpt = {str(s[2]) for s in self.samples}
            print(
                f"[TeethLandmarkDataset] Pre-loading {len(unique_obj)} scans "
                f"({len(self.samples)} tooth samples) … ", end="", flush=True
            )
            self._scan_cache  = {}
            self._label_cache = {}
            self._kpt_cache   = {}
            for obj_str in unique_obj:
                v, n = parsed.get(obj_str) or _parse_obj_verts_normals(Path(obj_str))
                self._scan_cache[obj_str] = (v, n)
            for ann_str in unique_ann:
                with open(ann_str) as f:
                    ann_data = json.load(f)
                # Determine N from matching scan
                N = len(self._scan_cache[ann_str.replace(".json", ".obj")][0]) \
                    if ann_str.replace(".json", ".obj") in self._scan_cache else 0
                raw = ann_data.get("labels", [0] * N)
                self._label_cache[ann_str] = np.array(raw, dtype=np.int64)
            self._kpt_cache = self._kpt_by_tooth
            print("done.")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        """
        Returns:
            xyz_norm:      (npoints, 3)        float32 — z-score normalised positions
            features:      (npoints, 6)        float32 — normals + centroid offsets
            dist_targets:  (num_heads, npoints) float32
            offset_targets:(num_heads, npoints, 3) float32
            fdi:           int — FDI tooth label (for reference)
        """
        obj_path, ann_path, kpt_path, fdi = self.samples[idx]

        # 1. Load from cache or parse from disk
        if self._scan_cache is not None:
            verts, normals = self._scan_cache[str(obj_path)]
            verts   = verts.copy()
            normals = normals.copy()
            all_labels = self._label_cache[str(ann_path)].copy()
            kpt_data   = self._kpt_cache[str(kpt_path)]
        else:
            verts, normals = _parse_obj_verts_normals(obj_path)
            with open(ann_path) as f:
                ann = json.load(f)
            all_labels = np.array(ann.get("labels", [0] * len(verts)), dtype=np.int64)
            kpt_data   = self._kpt_by_tooth[str(kpt_path)]

        jaw_mean = verts.mean(axis=0)

        # 2. Keep only vertices belonging to this tooth
        mask = (all_labels == fdi)
        if mask.sum() < 8:
            mask = np.ones(len(verts), dtype=bool)

        tooth_verts   = verts[mask]
        tooth_normals = normals[mask]

        # 3. Z-score normalise (per-scan mean, global std)
        xyz_norm = (tooth_verts - jaw_mean) / Z_SCORE_STD

        # 4. Subsample to npoints
        N = len(xyz_norm)
        if N > self.npoints:
            if self.sampling == "fps":
                sel = _fps_np(xyz_norm, self.npoints)
            else:
                sel = _random_sample_idx(N, self.npoints)
            xyz_norm      = xyz_norm[sel]
            tooth_normals = tooth_normals[sel]
        elif N < self.npoints:
            pad       = self.npoints - N
            idx_p     = np.random.choice(N, pad, replace=True)
            xyz_norm  = np.vstack([xyz_norm,  xyz_norm[idx_p]])
            tooth_normals = np.vstack([tooth_normals, tooth_normals[idx_p]])

        # 5. Centroid offsets in normalised space
        centroid     = xyz_norm.mean(axis=0)
        cent_offsets = xyz_norm - centroid          # (npoints, 3)

        # 6. Landmarks for this tooth
        tooth_kpts = kpt_data.get(str(fdi), {})

        # 7. Build GT per head
        num_heads      = len(LANDMARK_HEADS)
        dist_targets   = np.full((num_heads, self.npoints), MAX_DIST, dtype=np.float32)
        offset_targets = np.zeros((num_heads, self.npoints, 3), dtype=np.float32)

        for kpt_key, head_idx in _KPT_KEY_TO_HEAD.items():
            raw = tooth_kpts.get(kpt_key)
            if raw is None:
                continue
            # May be a single point or a list of points (e.g. multiple cusps)
            if isinstance(raw[0], (int, float)):
                lm_mm_list = [np.array(raw, dtype=np.float32)]
            else:
                lm_mm_list = [np.array(p, dtype=np.float32) for p in raw]

            dist, off = _build_gt(xyz_norm, lm_mm_list, jaw_mean)
            # Keep the tighter (smaller) distance across multiple kpt keys for head 0
            better = dist < dist_targets[head_idx]
            dist_targets[head_idx]      = np.where(better, dist,           dist_targets[head_idx])
            offset_targets[head_idx]    = np.where(better[:, None],  off,  offset_targets[head_idx])

        # 8. Augmentation
        if self.augment:
            theta = random.uniform(0, 2 * np.pi)
            c, s  = np.cos(theta), np.sin(theta)
            R     = np.array([[c,-s,0],[s,c,0],[0,0,1]], dtype=np.float32)
            xyz_norm      = xyz_norm      @ R.T
            tooth_normals = tooth_normals @ R.T
            cent_offsets  = cent_offsets  @ R.T
            # Rotate offset targets too
            offset_targets = (offset_targets.reshape(-1, 3) @ R.T).reshape(num_heads, -1, 3)
            # Small jitter
            xyz_norm += np.random.normal(0, 0.002, xyz_norm.shape).astype(np.float32)

        features = np.concatenate([tooth_normals, cent_offsets], axis=1)   # (N, 6)

        return (
            torch.from_numpy(xyz_norm.astype(np.float32)),
            torch.from_numpy(features.astype(np.float32)),
            torch.from_numpy(dist_targets),
            torch.from_numpy(offset_targets.astype(np.float32)),
            fdi,
        )
