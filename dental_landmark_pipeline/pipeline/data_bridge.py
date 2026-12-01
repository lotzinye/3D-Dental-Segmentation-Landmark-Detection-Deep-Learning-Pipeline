"""
data_bridge.py
--------------
Converts TGNet's normalized tooth crops into 3DTeethLand PointTensor format.

TGNet coordinate space:  dimensionless, jaw Y normalised to [-0.8, 1.0]
3DTeethLand input space: millimetres, z-score normalised by std=17.3281 mm
"""

import numpy as np
import torch

from teethland import PointTensor

# TGNet maps the jaw Y-axis to the range [-0.8, 1.0] → span = 1.8 units
TGNET_Y_RANGE: float = 1.8

# 3DTeethLand global z-score std (from dataset statistics in transforms.py)
Z_SCORE_STD: float = 17.3281


def get_scale_factor(original_vertices_mm: np.ndarray) -> float:
    """
    Derive how many millimetres correspond to one Stage 1 normalised unit.

    Args:
        original_vertices_mm: (N, 3) float array of original mesh vertices in mm.

    Returns:
        scale_factor: float — mm per Stage 1 unit.
    """
    y_extent_mm = float(
        original_vertices_mm[:, 1].max() - original_vertices_mm[:, 1].min()
    )
    if y_extent_mm < 1e-6:
        raise ValueError("Original mesh has zero Y extent — check input mesh.")
    return y_extent_mm / TGNET_Y_RANGE


def tgnet_crop_to_pointtensor(
    cropped_feat: np.ndarray,
    scale_factor: float,
    jaw_mean: np.ndarray,
    device: str = "cuda",
) -> PointTensor:
    """
    Convert a single TGNet tooth crop to a 3DTeethLand PointTensor.

    Args:
        cropped_feat: (6, N) array — channels [X, Y, Z, Nx, Ny, Nz] in
                      TGNet normalised coordinates (tooth centred at origin).
        scale_factor: mm per TGNet unit, from get_scale_factor().
        jaw_mean: (3,) per-axis mean of the full jaw in mm (used for z-score
                  normalisation — must match what combined_pipeline.py uses).
        device: torch device string.

    Returns:
        PointTensor with:
            C  = (N, 3) z-score-normalised coordinates
            F  = (N, 9) features: [xyz_zscore, unit_normals, centroid_offsets]
                 matching the 9-channel format expected by LandmarkNet.
    """
    if isinstance(cropped_feat, np.ndarray):
        t = torch.from_numpy(cropped_feat).float()
    else:
        t = cropped_feat.float()

    t = t.to(device)

    xyz_mm   = t[:3].T * scale_factor   # (N, 3) mm, centred at TGNet origin
    normals  = t[3:].T                  # (N, 3) unit normals

    # Convert mm → z-score normalised space (same transform as ZScoreNormalize
    # in training: subtract jaw mean, divide by 17.3281).
    jaw_mean_t  = torch.from_numpy(jaw_mean).float().to(device)
    xyz_zscore  = (xyz_mm + jaw_mean_t) / Z_SCORE_STD   # (N, 3)

    # Centroid in z-score space (weighted mean of the crop — used as the
    # CentroidOffsetsAsFeatures reference point).
    centroid    = xyz_zscore.mean(dim=0, keepdim=True)    # (1, 3)
    cent_off    = xyz_zscore - centroid                    # (N, 3)

    features = torch.cat([xyz_zscore, normals, cent_off], dim=1)   # (N, 9)

    return PointTensor(
        coordinates=xyz_zscore,
        features=features,
        batch_counts=torch.tensor([xyz_zscore.shape[0]], device=device),
    )
