import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_luma() -> np.ndarray:
    """A deterministic normalized image with edges, texture, and flat regions."""

    rng = np.random.default_rng(7)
    image = np.full((72, 96), 0.35, dtype=np.float32)
    image[:, 32:64] = 0.72
    image[20:52, :] = np.maximum(image[20:52, :], 0.55)
    image += rng.normal(0, 0.015, image.shape).astype(np.float32)
    return np.clip(image, 0, 1).astype(np.float32)


@pytest.fixture
def shifted_pair(synthetic_luma):
    ref = synthetic_luma
    # A one-pixel right shift gives DIS a known forward-flow direction.
    nbr = np.roll(ref, 1, axis=1).astype(np.float32)
    nbr[:, 0] = 0.0
    return ref, nbr
