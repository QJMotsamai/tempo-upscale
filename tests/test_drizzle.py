import cv2
import numpy as np

from tempo_upscale.flow_drizzle import temporal_drizzle_luma


def test_forward_flow_aligns_neighbor_to_reference(shifted_pair):
    ref, nbr = shifted_pair
    fused = temporal_drizzle_luma([ref, nbr], 0, ref.shape[1], ref.shape[0])
    # If the flow direction is reversed, the neighbor is shifted farther away
    # and the fused result is worse than simply using the reference.
    assert np.mean((fused - ref) ** 2) < np.mean((nbr - ref) ** 2) * 0.25


def test_drizzle_upscales_and_stays_in_range(shifted_pair):
    ref, nbr = shifted_pair
    fused = temporal_drizzle_luma([ref, nbr], 0, ref.shape[1] * 2, ref.shape[0] * 2)
    assert fused.shape == (ref.shape[0] * 2, ref.shape[1] * 2)
    assert fused.dtype == np.float32
    assert float(fused.min()) >= 0.0 and float(fused.max()) <= 1.0
