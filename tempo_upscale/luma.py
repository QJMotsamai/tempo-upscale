"""Raw 4:2:0 frame parsing and 10-bit packing.

All core image math uses float32 planes normalized to ``[0, 1]``. This keeps
the algorithms independent of whether the source was 8-bit or 10-bit. FFmpeg
performs the source-range conversion when it decodes to 10-bit 4:2:0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Frame:
    """One decoded 4:2:0 frame with normalized float32 planes."""

    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    width: int
    height: int
    bit_depth: int = 10

    @property
    def chroma_width(self) -> int:
        return self.width // 2

    @property
    def chroma_height(self) -> int:
        return self.height // 2


def raw_frame_size(width: int, height: int, bit_depth: int = 10) -> int:
    """Number of bytes in one packed 4:2:0 frame."""

    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("4:2:0 frames require positive, even width and height")
    if bit_depth not in (8, 10):
        raise ValueError("Only 8-bit and 10-bit raw frames are supported")
    bytes_per_sample = 1 if bit_depth == 8 else 2
    return width * height * bytes_per_sample * 3 // 2


def _plane_to_float(
    data: np.ndarray, shape: tuple[int, int], bit_depth: int
) -> np.ndarray:
    maximum = float((1 << bit_depth) - 1)
    return data.reshape(shape).astype(np.float32) / maximum


def frame_from_raw(raw: bytes | bytearray, width: int, height: int, bit_depth: int = 10) -> Frame:
    """Parse one packed 4:2:0 frame into normalized Y, U, and V planes."""

    expected = raw_frame_size(width, height, bit_depth)
    if len(raw) != expected:
        raise ValueError(f"Expected {expected} raw bytes, got {len(raw)}")
    dtype = np.uint8 if bit_depth == 8 else "<u2"
    values = np.frombuffer(raw, dtype=dtype)
    y_size = width * height
    chroma_size = (width // 2) * (height // 2)
    y_end = y_size
    u_end = y_end + chroma_size
    y = _plane_to_float(values[:y_end], (height, width), bit_depth)
    u = _plane_to_float(values[y_end:u_end], (height // 2, width // 2), bit_depth)
    v = _plane_to_float(values[u_end:], (height // 2, width // 2), bit_depth)
    return Frame(y=y, u=u, v=v, width=width, height=height, bit_depth=bit_depth)


def _pack_plane_10le(plane: np.ndarray) -> bytes:
    clipped = np.clip(np.rint(plane * 1023.0), 0, 1023)
    return clipped.astype("<u2", copy=False).tobytes()


def pack_yuv420_10le(y: np.ndarray, u: np.ndarray, v: np.ndarray) -> bytes:
    """Pack normalized float planes as little-endian 10-bit 4:2:0."""

    if y.ndim != 2 or u.ndim != 2 or v.ndim != 2:
        raise ValueError("Y, U, and V must be two-dimensional planes")
    height, width = y.shape
    if width % 2 or height % 2:
        raise ValueError("10-bit 4:2:0 output requires even dimensions")
    if u.shape != (height // 2, width // 2) or v.shape != u.shape:
        raise ValueError("Chroma plane shape does not match luma plane shape")
    return b"".join((_pack_plane_10le(y), _pack_plane_10le(u), _pack_plane_10le(v)))
