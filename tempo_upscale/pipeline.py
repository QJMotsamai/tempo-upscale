"""Constant-RAM sliding-window TEMPO-IBP pipeline (Tier 1)."""

from __future__ import annotations

import os
from collections import deque
from typing import Callable, Deque, Optional

import cv2
import numpy as np

from .config import build_ladder, get_quality_preset
from .denoise import pre_restore
from .ffmpeg_io import RawVideoDecoder, RawVideoEncoder
from .ibp_ladder import run_ladder
from .luma import Frame, frame_from_raw, pack_yuv420_10le
from .probe import probe_media
from .sharpen import edge_masked_micro_grain


ProgressCallback = Callable[[int, Optional[int]], None]


def _discard_before(window: Deque[tuple[int, Frame]], index: int) -> None:
    while window and window[0][0] < index:
        window.popleft()


def upscale_video(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    target: str | int | None = "auto",
    quality: str = "balanced",
    codec: str = "libx265",
    crf: int = 18,
    preset: str = "medium",
    progress_callback: ProgressCallback | None = None,
) -> dict[str, object]:
    """Upscale one video to a video-only Matroska file using Tier 1.

    The decoder and encoder are both streaming subprocesses. Only a small
    indexed window of source frames is retained; the output frame count is
    independent of video length.
    """

    metadata = probe_media(input_path)
    width = int(metadata["width"])
    height = int(metadata["height"])
    fps = float(metadata["fps"])
    if width % 2 or height % 2:
        raise ValueError(
            f"Source dimensions {width}x{height} are odd. The 4:2:0 pipeline requires even dimensions."
        )
    if fps <= 0:
        raise ValueError("Could not determine a positive source frame rate")
    ladder = build_ladder(width, height, target)
    preset_values = get_quality_preset(quality)
    denoise_strength = float(preset_values.get("denoise_strength", 0.30))

    decoder = RawVideoDecoder(input_path, width, height)
    try:
        encoder = RawVideoEncoder(
            output_path,
            ladder.target_width,
            ladder.target_height,
            fps,
            codec=codec,
            crf=crf,
            preset=preset,
        )
    except Exception:
        decoder.abort()
        raise
    window: Deque[tuple[int, Frame]] = deque()
    next_center = 0
    total_frames = 0
    output_count = 0
    target_chroma_width = ladder.target_width // 2
    target_chroma_height = ladder.target_height // 2

    def process_center(center_index: int, latest_available: int) -> None:
        nonlocal output_count
        first = max(0, center_index - 2)
        last = min(center_index + 2, latest_available)
        indexed_neighbors = [
            (index, frame) for index, frame in window if first <= index <= last
        ]
        if not any(index == center_index for index, _frame in indexed_neighbors):
            raise RuntimeError(f"Internal window error: center frame {center_index} is missing")
        neighbors = [frame for _index, frame in indexed_neighbors]
        center_position = next(
            position
            for position, (index, _frame) in enumerate(indexed_neighbors)
            if index == center_index
        )
        luma_window = [frame.y for frame in neighbors]
        cleaned = pre_restore(luma_window, center_position, strength=denoise_strength)
        enhanced = run_ladder(
            cleaned, luma_window, center_position, ladder, quality=preset_values
        )
        if ladder.rungs:
            enhanced = edge_masked_micro_grain(enhanced)
        center_frame = indexed_neighbors[center_position][1]
        u_hi = cv2.resize(
            center_frame.u,
            (target_chroma_width, target_chroma_height),
            interpolation=cv2.INTER_LANCZOS4,
        )
        v_hi = cv2.resize(
            center_frame.v,
            (target_chroma_width, target_chroma_height),
            interpolation=cv2.INTER_LANCZOS4,
        )
        u_hi = np.clip(u_hi, 0.0, 1.0).astype(np.float32)
        v_hi = np.clip(v_hi, 0.0, 1.0).astype(np.float32)
        encoder.write_frame(pack_yuv420_10le(enhanced, u_hi, v_hi))
        output_count += 1
        if progress_callback is not None:
            progress_callback(output_count, total_frames if total_frames else None)

    def discard_for_next_center() -> None:
        _discard_before(window, next_center - 2)

    try:
        current_index = 0
        while True:
            raw = decoder.read_frame()
            if raw is None:
                break
            frame = frame_from_raw(raw, width, height, bit_depth=10)
            window.append((current_index, frame))
            total_frames = current_index + 1
            # Two frames of look-ahead give a three-to-five-frame window at
            # the start and a full five-frame window in steady state.
            while next_center + 2 <= current_index:
                process_center(next_center, current_index)
                next_center += 1
                discard_for_next_center()
            current_index += 1

        # Check decoder status before flushing the final one or two frames.
        decoder.close()
        if total_frames <= 0:
            raise RuntimeError("No video frames were decoded from the input")
        final_index = total_frames - 1
        while next_center < total_frames:
            process_center(next_center, final_index)
            next_center += 1
            discard_for_next_center()
        if output_count != total_frames:
            raise RuntimeError(
                f"Internal frame count mismatch: decoded {total_frames}, wrote {output_count}"
            )
        encoder.close()
    except Exception:
        encoder.abort()
        decoder.abort()
        raise

    return {
        "input": str(input_path),
        "output": str(output_path),
        "frames_written": output_count,
        "target_width": ladder.target_width,
        "target_height": ladder.target_height,
        "rungs": len(ladder),
        "tier": 1,
    }
