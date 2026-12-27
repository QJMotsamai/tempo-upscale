import numpy as np
import pytest

from tempo_upscale import pipeline
from tempo_upscale.luma import pack_yuv420_10le, raw_frame_size


class FakeDecoder:
    frames = []

    def __init__(self, input_path, width, height):
        self._frames = list(type(self).frames)
        self._index = 0

    def read_frame(self):
        if self._index >= len(self._frames):
            return None
        value = self._frames[self._index]
        self._index += 1
        return value

    def close(self):
        pass

    def abort(self):
        pass


class FakeEncoder:
    written = []

    def __init__(self, output_path, width, height, fps, **kwargs):
        self.frame_size = raw_frame_size(width, height, 10)
        type(self).written = []

    def write_frame(self, data):
        assert len(data) == self.frame_size
        type(self).written.append(data)

    def close(self):
        pass

    def abort(self):
        pass


@pytest.mark.parametrize("frame_count", [1, 2, 3, 5, 8])
def test_streaming_window_writes_every_frame(monkeypatch, frame_count):
    width, height = 32, 18
    rng = np.random.default_rng(frame_count)
    raw_frames = []
    for index in range(frame_count):
        y = np.full((height, width), 0.2 + index * 0.02, dtype=np.float32)
        u = np.full((height // 2, width // 2), 0.5, dtype=np.float32)
        v = np.full_like(u, 0.5, dtype=np.float32)
        raw_frames.append(pack_yuv420_10le(y, u, v))
    FakeDecoder.frames = raw_frames
    monkeypatch.setattr(pipeline, "RawVideoDecoder", FakeDecoder)
    monkeypatch.setattr(pipeline, "RawVideoEncoder", FakeEncoder)
    monkeypatch.setattr(
        pipeline,
        "probe_media",
        lambda _path: {"width": width, "height": height, "fps": 24.0},
    )
    result = pipeline.upscale_video("input.mkv", "output.mkv", target=36, quality="fast")
    assert result["frames_written"] == frame_count
    assert len(FakeEncoder.written) == frame_count
    assert all(len(frame) == raw_frame_size(64, 36, 10) for frame in FakeEncoder.written)
