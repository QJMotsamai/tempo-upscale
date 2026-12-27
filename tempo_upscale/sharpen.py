"""Conservative edge-guided upscaling and contrast-adaptive sharpening.

These are deterministic OpenCV/NumPy operations. They refine existing edges;
they do not synthesize new texture. The edge-guided stage is deliberately a
light NEDI-like refinement around a Lanczos base rather than a claim to be a
full research-grade NEDI implementation.
"""

from __future__ import annotations

import cv2
import numpy as np


def _check_image(image: np.ndarray) -> np.ndarray:
    array = np.asarray(image, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError("Expected a single-channel 2D image")
    return array


def edge_guided_upscale(
    image: np.ndarray, out_w: int, out_h: int, amount: float = 0.20
) -> np.ndarray:
    """Lanczos upscale with gradient-masked edge refinement.

    The gradient mask is computed at source resolution and resized to the
    destination. Flat regions therefore remain untouched, while existing edges
    receive a small, controlled refinement.
    """

    source = _check_image(image)
    if out_w <= 0 or out_h <= 0:
        raise ValueError("Output dimensions must be positive")
    base = cv2.resize(source, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4).astype(
        np.float32
    )
    if amount <= 0:
        return np.clip(base, 0.0, 1.0)

    gx = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    gradient_hi = cv2.resize(gradient, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
    # A soft mask avoids a hard edge/no-edge switch and suppresses flat noise.
    edge_mask = gradient_hi / (gradient_hi + 0.08)
    blur = cv2.GaussianBlur(base, (3, 3), 0, borderType=cv2.BORDER_REFLECT)
    detail = base - blur
    refined = base + float(amount) * edge_mask * detail
    return np.clip(refined, 0.0, 1.0).astype(np.float32)


def contrast_adaptive_sharpening(
    image: np.ndarray, amount: float = 0.25, threshold: float = 0.02
) -> np.ndarray:
    """CAS-inspired local-contrast-adaptive sharpening on one plane.

    Detail is weighted by local high-frequency energy. Flat areas get little or
    no sharpening, while real edges receive a conservative boost.
    """

    source = _check_image(image)
    if amount <= 0:
        return source.copy()
    if threshold <= 0:
        raise ValueError("threshold must be positive")
    blur = cv2.GaussianBlur(source, (3, 3), 0, borderType=cv2.BORDER_REFLECT)
    detail = source - blur
    local_energy = cv2.GaussianBlur(
        np.abs(detail), (5, 5), 0, borderType=cv2.BORDER_REFLECT
    )
    mask = local_energy / (local_energy + float(threshold))
    result = source + float(amount) * mask * detail
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def edge_masked_micro_grain(
    image: np.ndarray, amount: float = 0.65 / 1023.0, seed: int = 20261227
) -> np.ndarray:
    """Add deterministic, subtle 10-bit dithering without temporal flicker.

    A fixed 256x256 noise tile is reused for every frame, so the grain does not
    crawl between frames. The mask is slightly stronger around existing edges;
    a small baseline keeps smooth gradients from banding. This is dithering,
    not synthesized detail.
    """

    source = _check_image(image)
    if amount <= 0:
        return source.copy()
    rng = np.random.default_rng(seed)
    tile = rng.standard_normal((256, 256)).astype(np.float32)
    noise = np.tile(tile, (source.shape[0] // 256 + 1, source.shape[1] // 256 + 1))[
        : source.shape[0], : source.shape[1]
    ]
    gx = cv2.Sobel(source, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(source, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(gx, gy)
    edge_mask = gradient / (gradient + 0.08)
    mask = 0.35 + 0.65 * edge_mask
    return np.clip(source + float(amount) * noise * mask, 0.0, 1.0).astype(np.float32)


# Short alias useful to callers familiar with the AMD filter name.
cas = contrast_adaptive_sharpening
