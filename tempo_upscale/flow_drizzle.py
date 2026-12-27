"""Temporal sub-pixel fusion on the luma plane.

The DIS optical-flow direction matters. OpenCV's ``calc(ref, nbr)`` returns the
displacement from the reference image into the neighbor image. ``cv2.remap``
samples the neighbor at ``x + flow``, which is exactly the warp needed to align
that neighbor onto the reference grid. The synthetic tests in ``tests/`` cover
this direction explicitly.
"""

from __future__ import annotations

from typing import Sequence

import cv2
import numpy as np


# A 12/255 luma-level sigma from the original 8-bit formulation, expressed in
# the normalized [0, 1] domain used by the package.
PHOTOMETRIC_SIGMA = 12.0 / 255.0
CENTER_WEIGHT = 1.5


def _as_uint8(plane: np.ndarray) -> np.ndarray:
    """DIS requires 8-bit input; this quantization is only for flow estimation."""

    return np.clip(np.rint(plane * 255.0), 0, 255).astype(np.uint8)


def _dis_factory(preset: str):
    key = preset.strip().lower()
    if key == "fast":
        value = cv2.DISOPTICAL_FLOW_PRESET_FAST
    elif key == "medium":
        value = cv2.DISOPTICAL_FLOW_PRESET_MEDIUM
    else:
        raise ValueError("DIS preset must be 'fast' or 'medium'")
    return cv2.DISOpticalFlow_create(value)


def temporal_drizzle_luma(
    frames_y: Sequence[np.ndarray],
    center_idx: int,
    out_w: int,
    out_h: int,
    dis_preset: str = "fast",
) -> np.ndarray:
    """Fuse a small temporal window onto an upscaled reference grid.

    Parameters are normalized float32 luma planes. The center frame receives a
    higher weight; neighboring frames are warped with DIS flow and rejected
    when their photometric consistency is poor. No synthetic texture is added.
    """

    if not frames_y:
        raise ValueError("At least one luma frame is required")
    if not 0 <= center_idx < len(frames_y):
        raise IndexError("center_idx is outside the temporal window")
    ref = np.asarray(frames_y[center_idx], dtype=np.float32)
    if ref.ndim != 2:
        raise ValueError("Luma frames must be single-channel 2D arrays")
    source_h, source_w = ref.shape
    if out_w <= 0 or out_h <= 0:
        raise ValueError("Output dimensions must be positive")

    base_hi = cv2.resize(
        ref, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4
    ).astype(np.float32)
    accum = base_hi * CENTER_WEIGHT
    weight_sum = np.full((out_h, out_w), CENTER_WEIGHT, dtype=np.float32)

    dis = _dis_factory(dis_preset)
    ref_u8 = _as_uint8(ref)
    scale_x = out_w / source_w
    scale_y = out_h / source_h
    # Broadcastable grids avoid allocating two additional full-size arrays.
    grid_x = np.arange(out_w, dtype=np.float32)[None, :]
    grid_y = np.arange(out_h, dtype=np.float32)[:, None]
    sigma_sq = PHOTOMETRIC_SIGMA * PHOTOMETRIC_SIGMA

    for idx, neighbor in enumerate(frames_y):
        if idx == center_idx:
            continue
        nbr = np.asarray(neighbor, dtype=np.float32)
        if nbr.shape != ref.shape:
            raise ValueError("All temporal luma frames must have the same shape")
        # ref -> nbr is the forward flow expected by the remap below.
        flow = dis.calc(ref_u8, _as_uint8(nbr), None)
        if flow is None:
            continue
        flow_hi = cv2.resize(
            flow, (out_w, out_h), interpolation=cv2.INTER_LINEAR
        )
        map_x = grid_x + flow_hi[..., 0] * scale_x
        map_y = grid_y + flow_hi[..., 1] * scale_y
        nbr_hi = cv2.resize(
            nbr, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4
        ).astype(np.float32)
        warped = cv2.remap(
            nbr_hi,
            map_x,
            map_y,
            interpolation=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )
        diff = warped - base_hi
        weight = np.exp(-(diff * diff) / (2.0 * sigma_sq)).astype(np.float32)
        accum += warped * weight
        weight_sum += weight

    return np.clip(accum / np.maximum(weight_sum, 1e-6), 0.0, 1.0).astype(np.float32)
