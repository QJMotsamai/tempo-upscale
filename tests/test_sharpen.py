import numpy as np

from tempo_upscale.sharpen import (
    contrast_adaptive_sharpening,
    edge_guided_upscale,
    edge_masked_micro_grain,
)


def test_cas_leaves_flat_image_unchanged():
    flat = np.full((16, 16), 0.4, dtype=np.float32)
    result = contrast_adaptive_sharpening(flat, amount=0.5)
    assert np.allclose(result, flat)


def test_edge_guided_upscale_shape_and_range(synthetic_luma):
    result = edge_guided_upscale(synthetic_luma, 192, 144)
    assert result.shape == (144, 192)
    assert result.min() >= 0 and result.max() <= 1


def test_micro_grain_is_deterministic_and_bounded(synthetic_luma):
    first = edge_masked_micro_grain(synthetic_luma)
    second = edge_masked_micro_grain(synthetic_luma)
    assert np.array_equal(first, second)
    assert first.min() >= 0 and first.max() <= 1
