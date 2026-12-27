import cv2
import numpy as np

from tempo_upscale.ibp_ladder import source_anchored_ibp


def _downsample_error(source, estimate):
    low = cv2.resize(estimate, (source.shape[1], source.shape[0]), interpolation=cv2.INTER_AREA)
    return float(np.mean((source - low) ** 2))


def test_ibp_reduces_source_reprojection_error(synthetic_luma):
    high = cv2.resize(synthetic_luma, (192, 144), interpolation=cv2.INTER_LANCZOS4)
    before = _downsample_error(synthetic_luma, high)
    refined = source_anchored_ibp(synthetic_luma, high, iterations=4, gain=0.45)
    after = _downsample_error(synthetic_luma, refined)
    assert after < before


def test_ibp_constant_image_is_stable(synthetic_luma):
    constant = np.full_like(synthetic_luma, 0.4)
    high = cv2.resize(constant, (192, 144), interpolation=cv2.INTER_LANCZOS4)
    refined = source_anchored_ibp(constant, high, iterations=3)
    assert np.allclose(refined, 0.4, atol=1e-5)
