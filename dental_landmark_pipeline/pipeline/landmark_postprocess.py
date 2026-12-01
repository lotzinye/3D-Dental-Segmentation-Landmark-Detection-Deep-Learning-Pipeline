"""
landmark_postprocess.py
-----------------------
Extracts final landmark (x, y, z) coordinates from a 3DTeethLand
landmark head output (distance score + 3D offset vector per point).

Logic mirrors fullnet.py lines 334-346 in the original 3DTeethLand repo.
"""

from typing import Optional

import torch

from teethland import PointTensor
from teethland.cluster import cluster

# Default candidate-inclusion threshold (z-score units; multiply by 17.3281 to get mm).
# 0.15 z-score ≈ 2.60 mm — matches the reference fullnet.py inference threshold.
DIST_THRESH: float = 0.15   # z-score units (~2.60 mm)

# Head-specific dist_thresh overrides.
# MesialDistal was trained with LandmarkLoss(dist_thresh=0.10); using 0.15 at inference
# pulls in noisy points from adjacent teeth at the narrow contact margins, degrading DBSCAN
# quality and 2-means convergence.  Match training to keep the candidate pool clean.
DIST_THRESH_BY_HEAD: dict = {
    "MesialDistal": 0.10,   # matches training LandmarkLoss(dist_thresh=0.10) (~1.73 mm)
}

# DBSCAN params for merging nearby candidate points into one landmark.
# 0.03 z-score ≈ 0.52 mm epsilon; min_points must stay in sync with dbscan_cfg
# in combined_pipeline.py and eval_miccai.py.
CLUSTER_MAX_DIST: float = 0.03   # z-score units (~0.52 mm)
CLUSTER_MIN_PTS:  int   = 20

# Head-specific min_points for DBSCAN clustering.
MIN_POINTS_BY_HEAD: dict = {
    "MesialDistal": 3,      # Sparse predictions at tooth contact margins; needs 2 clusters
    "FacialPoint": 15,      # Semi-sparse predictions on facial surface band
    "Cusp": 20,             # Dense predictions on occlusal surface
    "InnerPoint": 20,       # Dense predictions in central fossa/pit
    "OuterPoint": 20,       # Dense predictions along buccal contour
}

# Minimum separation (in z-score units) required between the two MesialDistal centroids.
# Mesial and distal contact points are typically 2-6 mm apart (0.12-0.35 z-score).
# Below this, the two "clusters" are considered the same landmark.
_MD_MIN_SEP: float = 0.10   # ~1.73 mm


def _two_means_mesial_distal(
    candidates: PointTensor,
    min_sep: float,
    min_points: int,
) -> Optional[PointTensor]:
    """
    Fit an iterative weighted 2-means to candidate points for the MesialDistal head.

    The MesialDistal head is trained jointly on Mesial (cls 0) + Distal (cls 1), so
    its candidate cloud is often bimodal — one lobe near the mesial contact point and
    one near the distal.  DBSCAN with a hard min_points threshold can miss this when
    the candidate density is low.  2-means is more suited here because:
      - It always tries to partition the cloud into exactly 2 groups.
      - Initialization by pole-finding (max-weight seed + farthest seed) gives a good
        start even for sparse, elongated distributions.
      - Validation (centres must be ≥ `min_sep` apart) rejects spurious splits of a
        genuinely unimodal distribution (one contact point visible).

    Args:
        candidates: PointTensor with .C (M, 3) positions and .F (M, 1) weights.
        min_sep:    Minimum z-score distance between the two output centroids.
                    Splits closer than this are rejected (returns None).
        min_points: Minimum number of candidates in each cluster; splits that leave
                    either cluster below this size are rejected.

    Returns:
        2-row PointTensor (two centroids + confidences), or None if 2-means cannot
        produce two well-separated clusters.
    """
    coords  = candidates.C        # (M, 3)
    weights = candidates.F[:, 0]  # (M,)
    M = coords.shape[0]

    if M < 2 * min_points:
        return None

    # ── Seed initialisation ────────────────────────────────────────────────
    # Seed 1: highest-weight candidate.
    s1 = coords[weights.argmax()]

    # Seed 2: highest-weight candidate that is at least min_sep from seed 1.
    dists_s1   = torch.linalg.norm(coords - s1, dim=1)
    far_mask   = dists_s1 >= min_sep
    if far_mask.sum() == 0:
        return None   # all candidates are within min_sep of each other → unimodal
    far_weights = weights.clone()
    far_weights[~far_mask] = 0.0
    s2 = coords[far_weights.argmax()]

    # ── Iterative refinement (up to 10 steps) ─────────────────────────────
    c1, c2 = s1.clone(), s2.clone()
    for _ in range(10):
        d1 = torch.linalg.norm(coords - c1, dim=1)
        d2 = torch.linalg.norm(coords - c2, dim=1)
        assign = (d2 < d1).long()   # 0 → cluster 1, 1 → cluster 2

        m1 = assign == 0
        m2 = assign == 1
        if m1.sum() < min_points or m2.sum() < min_points:
            return None   # one cluster collapsed

        w1 = weights[m1] / (weights[m1].sum() + 1e-8)
        w2 = weights[m2] / (weights[m2].sum() + 1e-8)
        new_c1 = (coords[m1] * w1[:, None]).sum(0)
        new_c2 = (coords[m2] * w2[:, None]).sum(0)

        if (torch.linalg.norm(new_c1 - c1) + torch.linalg.norm(new_c2 - c2)) < 1e-6:
            break
        c1, c2 = new_c1, new_c2

    # ── Validate separation ────────────────────────────────────────────────
    if torch.linalg.norm(c1 - c2) < min_sep:
        return None   # converged to nearly the same point → unimodal distribution

    # ── Build output PointTensor ───────────────────────────────────────────
    d1 = torch.linalg.norm(coords - c1, dim=1)
    d2 = torch.linalg.norm(coords - c2, dim=1)
    assign = (d2 < d1).long()

    centres, confs = [], []
    for cid, centroid in enumerate([c1, c2]):
        mask = assign == cid
        conf = weights[mask].mean().unsqueeze(0).unsqueeze(1)
        centres.append(centroid.unsqueeze(0))
        confs.append(conf)

    return PointTensor(
        coordinates=torch.cat(centres, dim=0),
        features=torch.cat(confs, dim=0),
        batch_counts=torch.tensor([2], device=coords.device),
    )


def extract_landmarks(
    head_output: PointTensor,
    head_name: str = None,
    dist_thresh:      float = None,
    max_neighbor_dist: float = CLUSTER_MAX_DIST,
    min_points:        int   = None,
) -> Optional[PointTensor]:
    """
    Post-process one landmark head's output into final landmark coordinates.

    Args:
        head_output: PointTensor where
            head_output.C  = (N, 3) point coordinates in z-score space
            head_output.F  = (N, 4):
                               col 0: predicted distance to landmark (z-score units)
                               cols 1-3: predicted (dx, dy, dz) offset to landmark
        head_name:         name of the landmark head ("MesialDistal", "FacialPoint", etc.)
                           used to look up head-specific dist_thresh and min_points overrides.
        dist_thresh:       candidate inclusion threshold (z-score units). If None, looks up
                           DIST_THRESH_BY_HEAD[head_name], falling back to DIST_THRESH.
        max_neighbor_dist: DBSCAN epsilon (z-score units, ~0.52 mm).
        min_points:        DBSCAN minimum cluster size. If None, looks up
                           MIN_POINTS_BY_HEAD[head_name], falling back to CLUSTER_MIN_PTS.

    Returns:
        PointTensor of detected landmarks:
            .C = (K, 3) landmark positions in z-score space
            .F = (K, 1) confidence scores in [0, 1]
        Returns None if fewer than min_points candidate points survive the threshold.
    """
    # Determine effective dist_thresh
    if dist_thresh is None:
        if head_name and head_name in DIST_THRESH_BY_HEAD:
            dist_thresh = DIST_THRESH_BY_HEAD[head_name]
        else:
            dist_thresh = DIST_THRESH

    # Determine effective min_points
    if min_points is None:
        if head_name and head_name in MIN_POINTS_BY_HEAD:
            min_points = MIN_POINTS_BY_HEAD[head_name]
        else:
            min_points = CLUSTER_MIN_PTS

    distances = head_output.F[:, 0]   # (N,)
    offsets   = head_output.F[:, 1:]  # (N, 3)

    mask = distances < dist_thresh
    if mask.sum() < min_points:
        return None

    # Landmark position = mesh point + predicted offset
    coords  = head_output.C[mask] + offsets[mask]           # (M, 3)
    dists   = distances[mask].clamp(0.0, dist_thresh)        # (M,)
    weights = (dist_thresh - dists) / dist_thresh            # (M,) higher = closer = better

    candidates = PointTensor(
        coordinates=coords,
        features=weights.unsqueeze(1),
        batch_counts=torch.tensor([coords.shape[0]], device=coords.device),
    )

    detected = cluster(
        candidates,
        max_neighbor_dist=max_neighbor_dist,
        min_points=min_points,
        weighted_cluster=True,
        weighted_average=True,
    )

    # The MesialDistal head must produce TWO cluster centres per tooth.
    # When DBSCAN yields < 2 clusters, fall back to iterative weighted 2-means
    # which is better suited to the bimodal mesial/distal candidate distribution.
    if head_name == "MesialDistal" and detected.C.shape[0] < 2:
        two_means = _two_means_mesial_distal(candidates, _MD_MIN_SEP, min_points)
        if two_means is not None:
            detected = two_means

    return detected
