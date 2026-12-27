"""Source-anchored iterative back-projection and the +360 ladder loop."""

from __future__ import annotations

from typing import Mapping, Sequence

import cv2
import numpy as np

from .config import Ladder, get_quality_preset
from .flow_drizzle import temporal_drizzle_luma
from .sharpen import contrast_adaptive_sharpening, edge_guided_upscale


def source_anchored_ibp(
    orig_y: np.ndarray,
    current_hi: np.ndarray,
    iterations: int = 3,
    gain: float = 0.45,
) -> np.ndarray:
    """Constrain an upscaled frame to the pre-restored source frame.

    Every iteration simulates the camera by downsampling the current high-res
    estimate, measures the residual against the source, and back-projects that
    residual. Anchoring to the *original source resolution* at every rung is
    what prevents drift across a long ladder.
    """

    source = np.asarray(orig_y, dtype=np.float32)
    estimate = np.asarray(current_hi, dtype=np.float32).copy()
    if source.ndim != 2 or estimate.ndim != 2:
        raise ValueError("IBP expects single-channel 2D planes")
    if iterations < 0:
        raise ValueError("iterations cannot be negative")
    if not 0.0 <= gain <= 1.0:
        raise ValueError("gain must be between 0 and 1")
    if estimate.shape == source.shape or iterations == 0:
        return np.clip(estimate, 0.0, 1.0)

    original_h, original_w = source.shape
    high_h, high_w = estimate.shape
    for _ in range(iterations):
        simulated_low = cv2.resize(
            estimate, (original_w, original_h), interpolation=cv2.INTER_AREA
        )
        error_low = source - simulated_low
        error_hi = cv2.resize(
            error_low, (high_w, high_h), interpolation=cv2.INTER_CUBIC
        )
        estimate = np.clip(estimate + float(gain) * error_hi, 0.0, 1.0)
    return estimate.astype(np.float32)


def run_ladder(
    source_y: np.ndarray,
    window_y: Sequence[np.ndarray],
    center_idx: int,
    ladder: Ladder,
    quality: str | Mapping[str, object] = "balanced",
) -> np.ndarray:
    """Run temporal fusion once, then progressive single-frame rungs.

    ``source_y`` is the pre-restored center frame and is also the IBP anchor.
    The center entry in ``window_y`` is replaced with that cleaned frame so the
    first rung and the anchor agree. Later rungs do not use optical flow; this
    is what keeps high-target jobs bounded on CPU.
    """

    if isinstance(quality, str):
        preset = get_quality_preset(quality)
    else:
        preset = dict(quality)
    source = np.asarray(source_y, dtype=np.float32)
    if not ladder.rungs:
        return source.copy()

    window = [np.asarray(frame, dtype=np.float32) for frame in window_y]
    if not 0 <= center_idx < len(window):
        raise IndexError("center_idx is outside the temporal window")
    window[center_idx] = source

    current = source
    for rung_index, rung in enumerate(ladder.rungs):
        if rung_index == 0:
            current = temporal_drizzle_luma(
                window,
                center_idx,
                rung.width,
                rung.height,
                dis_preset=str(preset.get("dis_preset", "fast")),
            )
        else:
            current = edge_guided_upscale(current, rung.width, rung.height)
            current = contrast_adaptive_sharpening(
                current, amount=float(preset.get("cas_amount", 0.25))
            )
        current = source_anchored_ibp(
            source,
            current,
            iterations=int(preset.get("ibp_iterations", 3)),
            gain=float(preset.get("ibp_gain", 0.45)),
        )
    return np.clip(current, 0.0, 1.0).astype(np.float32)
