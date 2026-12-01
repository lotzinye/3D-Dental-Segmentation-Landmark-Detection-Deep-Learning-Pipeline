"""
seg_dataset.py
--------------
PyTorch Dataset for Stage-1 segmentation training.

Expected directory layout (Teeth3DS format):
    root/
      {PATIENT_ID}/
        {PATIENT_ID}_{jaw}.obj        — mesh (vertices + normals)
        {PATIENT_ID}_{jaw}.json       — per-vertex FDI labels

The JSON annotation file must contain a key "labels" mapping to a list of
integers of length equal to the number of mesh vertices.  Label 0 = gingiva;
labels 11–48 = FDI tooth numbers.  This loader remaps FDI numbers to a
compact 0–16 class index:
    0           → class 0  (gingiva)
    11–18 (UL)  → classes 1–8
    21–28 (UR)  → classes 9–16
    31–48       → merged into the nearest 1–16 range (lower jaw shares indices)

For each scan the dataset:
  1. Parses xyz and normals from the OBJ file.
  2. Loads per-vertex FDI labels from the companion JSON.
  3. Subsamples to `npoints` via FPS (quality) or random (speed).
  4. Applies optional data augmentation (rotation, scaling, jitter).
  5. Returns (xyz, normals, labels) as float32 / long tensors.

Speed modes
-----------
  preload=True (default): all scans are parsed once at __init__ and kept in
      RAM. Eliminates repeated disk I/O.  ~2 GB for 1200 scans on Teeth3DS.
  sampling="random" (default): O(1) random subsampling replaces the O(N·n)
      FPS loop. Essential for training throughput on a 6-hour wall clock.
      Use sampling="fps" only for final evaluation runs.
"""

import json
import random
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset


def _random_sample(n_total: int, n_want: int) -> np.ndarray:
    """O(1) random subsampling — replaces _fps_np for training."""
    if n_want >= n_total:
        return np.arange(n_total)
    return np.random.choice(n_total, n_want, replace=False)

# ---------------------------------------------------------------------------
# FDI → compact class-index mapping
# ---------------------------------------------------------------------------
# We treat upper and lower jaws separately but map to the same 1-16 range so
# the model learns tooth shape rather than jaw-specific positions.
_FDI_TO_IDX: dict[int, int] = {}
for _q, _base in [(1, 1), (2, 9), (3, 1), (4, 9)]:
    for _t in range(1, 9):
        _FDI_TO_IDX[_q * 10 + _t] = _base + _t - 1


def _fdi_to_class(fdi: int) -> int:
    """Map FDI label to compact 0–16 class index."""
    if fdi == 0:
        return 0
    return _FDI_TO_IDX.get(fdi, 0)   # unknown → gingiva


# ---------------------------------------------------------------------------
# OBJ parser (reused from the main pipeline)
# ---------------------------------------------------------------------------

def _vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Area-weighted per-vertex normals (sum of incident face normals); zeros if no faces."""
    normals = np.zeros_like(verts)
    if len(faces):
        v0, v1, v2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)  # length = 2 x face area
        for k in range(3):
            np.add.at(normals, faces[:, k], fn)
    return normals


def _parse_obj(path: Path):
    """
    Parse an OBJ file and return (vertices, normals) as float32 numpy arrays.
    Normals are per-vertex (averaged across faces that share a vertex if the
    OBJ uses face-normal indexing, otherwise taken directly from vn entries).
    Returns:
        verts:   (N, 3) float32
        normals: (N, 3) float32  (unit-length)
    """
    verts, norms_raw, faces = [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("v "):
                verts.append(list(map(float, line.split()[1:4])))
            elif line.startswith("vn "):
                norms_raw.append(list(map(float, line.split()[1:4])))
            elif line.startswith("f "):
                idx = [int(t.split("/")[0]) - 1 for t in line.split()[1:]]
                faces.extend([idx[0], idx[k], idx[k + 1]] for k in range(1, len(idx) - 1))

    verts = np.array(verts, dtype=np.float32)

    if len(norms_raw) == len(verts):
        normals = np.array(norms_raw, dtype=np.float32)
    else:
        # Teeth3DS OBJs carry no "vn" lines: derive per-vertex normals from the faces
        normals = _vertex_normals(verts, np.array(faces, dtype=np.int64).reshape(-1, 3))

    # Normalise to unit length, guard against zero vectors
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(norms > 0, norms, 1.0)
    return verts, normals


# ---------------------------------------------------------------------------
# Farthest Point Sampling (numpy, used at dataset __getitem__ time)
# ---------------------------------------------------------------------------

def _fps_np(xyz: np.ndarray, n: int) -> np.ndarray:
    """Return indices of n FPS-sampled points from xyz (N, 3)."""
    N = len(xyz)
    if n >= N:
        return np.arange(N)
    selected = [random.randint(0, N - 1)]
    dist = np.full(N, np.inf)
    for _ in range(n - 1):
        d = np.sum((xyz - xyz[selected[-1]]) ** 2, axis=1)
        dist = np.minimum(dist, d)
        selected.append(int(np.argmax(dist)))
    return np.array(selected, dtype=np.int64)


# ---------------------------------------------------------------------------
# Dataset class
# ---------------------------------------------------------------------------

class TeethSegDataset(Dataset):
    """
    Segmentation training dataset for Teeth3DS.

    Args:
        root:        path to the Teeth3DS root directory
        split_file:  path to a text file with one scan stem per line
                     (e.g. "01F4JV8X_upper").  If None, all scans are used.
        npoints:     number of points sampled per scan (default 10 000)
        augment:     apply random rotation / scale / jitter during training
        preload:     if True (default), parse all OBJ/JSON files at __init__
                     and cache in RAM.  Eliminates per-epoch disk I/O.
        sampling:    "random" (default, fast O(1)) or "fps" (slow O(N·n),
                     use only for evaluation).
    """

    NUM_CLASSES = 17   # 0 = gingiva, 1–16 = teeth

    def __init__(
        self,
        root: str,
        split_file: Optional[str] = None,
        npoints: int = 10_000,
        augment: bool = True,
        preload: bool = True,
        sampling: str = "random",
    ):
        self.root     = Path(root)
        self.npoints  = npoints
        self.augment  = augment
        self.sampling = sampling

        # Collect all (obj_path, json_path) pairs
        if split_file is not None:
            stems = Path(split_file).read_text().splitlines()
            stems = [s.strip() for s in stems if s.strip()]
            pairs = []
            for stem in stems:
                pid, jaw = stem.split("_")[0], stem.split("_")[-1]
                d    = self.root / pid if (self.root / pid / f"{stem}.obj").exists() else self.root / jaw / pid
                obj  = d / f"{stem}.obj"   # root/{pid}/ or root/{upper|lower}/{pid}/
                ann  = d / f"{stem}.json"
                if obj.exists() and ann.exists():
                    pairs.append((obj, ann))
        else:
            pairs = []
            for obj in sorted(self.root.rglob("*.obj")):
                ann = obj.with_suffix(".json")
                if ann.exists():
                    pairs.append((obj, ann))

        if not pairs:
            raise FileNotFoundError(
                f"No valid (OBJ + JSON) pairs found under {root}"
            )
        self.pairs = pairs

        # Optional in-memory cache
        self._cache = None
        if preload:
            print(f"[TeethSegDataset] Pre-loading {len(pairs)} scans ... ", end="", flush=True)
            self._cache = []
            for obj_path, ann_path in pairs:
                verts, normals = _parse_obj(obj_path)
                with open(ann_path, "r") as f:
                    ann = json.load(f)
                raw_labels = ann.get("labels", [0] * len(verts))
                labels = np.array([_fdi_to_class(l) for l in raw_labels], dtype=np.int64)
                self._cache.append((verts, normals, labels))
            print("done.")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        """
        Returns:
            xyz:    (npoints, 3) float32 — normalised point positions
            normals:(npoints, 3) float32 — surface normals
            labels: (npoints,)   long    — class indices 0–16
        """
        # 1. Load from cache or parse from disk
        if self._cache is not None:
            verts, normals, labels = self._cache[idx]
            verts   = verts.copy()
            normals = normals.copy()
            labels  = labels.copy()
        else:
            obj_path, ann_path = self.pairs[idx]
            verts, normals = _parse_obj(obj_path)
            with open(ann_path, "r") as f:
                ann = json.load(f)
            raw_labels = ann.get("labels", [0] * len(verts))
            labels = np.array([_fdi_to_class(l) for l in raw_labels], dtype=np.int64)

        # 2. Subsample
        N = len(verts)
        if N > self.npoints:
            if self.sampling == "fps":
                idx_s = _fps_np(verts, self.npoints)
            else:
                idx_s = _random_sample(N, self.npoints)
            verts   = verts[idx_s]
            normals = normals[idx_s]
            labels  = labels[idx_s]
        elif N < self.npoints:
            pad   = self.npoints - N
            idx_p = np.random.choice(N, pad, replace=True)
            verts   = np.vstack([verts,   verts[idx_p]])
            normals = np.vstack([normals, normals[idx_p]])
            labels  = np.concatenate([labels, labels[idx_p]])

        # 4. Centre + scale (z-score-like normalisation for the scan)
        mean = verts.mean(axis=0)
        verts -= mean
        scale = np.abs(verts).max() + 1e-6
        verts /= scale

        # 5. Augmentation (training only)
        if self.augment:
            # Random rotation around z-axis
            theta = random.uniform(0, 2 * np.pi)
            c, s  = np.cos(theta), np.sin(theta)
            R     = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)
            verts   = verts   @ R.T
            normals = normals @ R.T

            # Random uniform scaling  [0.8, 1.25]
            sc = random.uniform(0.8, 1.25)
            verts *= sc

            # Gaussian jitter
            verts += np.random.normal(0, 0.005, verts.shape).astype(np.float32)

        return (
            torch.from_numpy(verts.astype(np.float32)),
            torch.from_numpy(normals.astype(np.float32)),
            torch.from_numpy(labels),
        )
