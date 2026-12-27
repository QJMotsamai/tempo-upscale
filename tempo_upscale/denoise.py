"""Step-0 pre-restoration: light deblocking and temporal denoise on luma."""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


_PHOTOMETRIC_SIGMA = 12.0 / 255.0


def pre_restore(
    frames_y: Sequence[np.ndarray], center_idx: int, strength: float = 0.30
) -> np.ndarray:
    """Clean the center luma frame before any upscaling.

    A small bilateral filter suppresses 8x8 block/mosquito noise while retaining
    edges. Immediate temporal neighbors are then averaged only where their
    photometric difference is small, so fast motion does not create trails.
    """

    if not frames_y:
        raise ValueError("At least one luma frame is required")
    if not 0 <= center_idx < len(frames_y):
        raise IndexError("center_idx is outside the temporal window")
    if not 0.0 <= strength <= 1.0:
        raise ValueError("strength must be between 0 and 1")
    center = np.asarray(frames_y[center_idx], dtype=np.float32)
    if center.ndim != 2:
        raise ValueError("Luma frames must be single-channel 2D arrays")

    # Edge-preserving spatial cleanup. Sigma values are in normalized units.
    spatial = cv2.bilateralFilter(
        center, d=5, sigmaColor=0.035, sigmaSpace=5.0, borderType=cv2.BORDER_REFLECT
    ).astype(np.float32)
    if strength == 0.0 or len(frames_y) == 1:
        return np.clip(spatial, 0.0, 1.0)

    accum = spatial.copy()
    weight_sum = np.ones_like(spatial, dtype=np.float32)
    sigma_sq = _PHOTOMETRIC_SIGMA * _PHOTOMETRIC_SIGMA
    for idx, neighbor in enumerate(frames_y):
        if idx == center_idx or abs(idx - center_idx) > 1:
            continue
        nbr = np.asarray(neighbor, dtype=np.float32)
        if nbr.shape != center.shape:
            raise ValueError("All temporal luma frames must have the same shape")
        diff = nbr - spatial
        weight = np.exp(-(diff * diff) / (2.0 * sigma_sq)).astype(np.float32)
        accum += nbr * weight
        weight_sum += weight
    temporal = accum / np.maximum(weight_sum, 1e-6)
    cleaned = (1.0 - float(strength)) * spatial + float(strength) * temporal
    return np.clip(cleaned, 0.0, 1.0).astype(np.float32)
