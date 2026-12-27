import numpy as np

from tempo_upscale.luma import frame_from_raw, pack_yuv420_10le, raw_frame_size


def test_10bit_raw_roundtrip():
    width, height = 4, 2
    y = np.full((height, width), 0.5, dtype=np.float32)
    u = np.full((height // 2, width // 2), 0.5, dtype=np.float32)
    v = np.full_like(u, 0.25, dtype=np.float32)
    raw = pack_yuv420_10le(y, u, v)
    assert len(raw) == raw_frame_size(width, height, 10)
    frame = frame_from_raw(raw, width, height, 10)
    assert np.allclose(frame.y, 0.5, atol=1 / 1023)
    assert np.allclose(frame.u, 0.5, atol=1 / 1023)
    assert np.allclose(frame.v, 0.25, atol=1 / 1023)


def test_8bit_raw_size():
    assert raw_frame_size(4, 2, 8) == 12
