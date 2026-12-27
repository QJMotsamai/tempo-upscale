"""Subprocess-based FFmpeg raw-video pipes and stream muxing helpers."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from fractions import Fraction
from pathlib import Path
from typing import Iterable


DECODE_PIX_FMT = "yuv420p10le"
ENCODE_PIX_FMT = "yuv420p10le"


def find_ffmpeg() -> str | None:
    return os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")


def _require_ffmpeg() -> str:
    executable = find_ffmpeg()
    if not executable:
        raise RuntimeError(
            "ffmpeg was not found. Install FFmpeg or set FFMPEG_BINARY to its path."
        )
    return executable


def _drain_stderr(stream, chunks: list[str]) -> None:
    try:
        for line in iter(stream.readline, b""):
            chunks.append(line.decode("utf-8", errors="replace"))
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _stderr_text(chunks: Iterable[str]) -> str:
    return "".join(chunks).strip()


def raw_420_frame_size(width: int, height: int, bit_depth: int = 10) -> int:
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("4:2:0 raw video requires positive, even dimensions")
    if bit_depth not in (8, 10):
        raise ValueError("Only 8-bit and 10-bit raw video is supported")
    return width * height * (1 if bit_depth == 8 else 2) * 3 // 2


def fps_text(fps: float) -> str:
    if not fps or fps <= 0:
        raise ValueError("A positive frame rate is required")
    fraction = Fraction(float(fps)).limit_denominator(100000)
    return f"{fraction.numerator}/{fraction.denominator}"


class RawVideoDecoder:
    """Stream decoded 10-bit 4:2:0 frames from FFmpeg stdout."""

    def __init__(self, input_path: str | os.PathLike[str], width: int, height: int):
        self.width = width
        self.height = height
        self.frame_size = raw_420_frame_size(width, height, 10)
        self._stderr_chunks: list[str] = []
        command = [
            _require_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-autorotate",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            f"scale=in_range=auto:out_range=limited,format={DECODE_PIX_FMT}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            DECODE_PIX_FMT,
            "-vsync",
            "0",
            "pipe:1",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self._stderr_thread = threading.Thread(
            target=_drain_stderr, args=(self.process.stderr, self._stderr_chunks), daemon=True
        )
        self._stderr_thread.start()
        self._finished = False

    def read_frame(self) -> bytes | None:
        """Read exactly one frame, or return None at a clean EOF."""

        if self._finished:
            return None
        data = bytearray(self.frame_size)
        view = memoryview(data)
        offset = 0
        while offset < self.frame_size:
            count = self.process.stdout.readinto(view[offset:])
            if not count:
                break
            offset += count
        if offset == 0:
            self._finished = True
            return None
        if offset != self.frame_size:
            self._finished = True
            raise RuntimeError(
                f"FFmpeg returned a truncated raw frame ({offset}/{self.frame_size} bytes). "
                f"{_stderr_text(self._stderr_chunks)}"
            )
        return bytes(data)

    def close(self) -> None:
        if self.process.stdout is not None:
            self.process.stdout.close()
        try:
            return_code = self.process.wait(timeout=60)
        except subprocess.TimeoutExpired as exc:
            self.abort()
            raise RuntimeError("FFmpeg decoder did not exit within 60 seconds") from exc
        self._stderr_thread.join(timeout=5)
        self._finished = True
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg decoder exited with {return_code}: {_stderr_text(self._stderr_chunks)}"
            )

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._finished = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            self.abort()


class RawVideoEncoder:
    """Stream normalized raw 10-bit 4:2:0 frames into an FFmpeg encoder."""

    def __init__(
        self,
        output_path: str | os.PathLike[str],
        width: int,
        height: int,
        fps: float,
        codec: str = "libx265",
        crf: int = 18,
        preset: str = "medium",
    ):
        self.width = width
        self.height = height
        self.frame_size = raw_420_frame_size(width, height, 10)
        self._stderr_chunks: list[str] = []
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            _require_ffmpeg(),
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            ENCODE_PIX_FMT,
            "-video_size",
            f"{width}x{height}",
            "-framerate",
            fps_text(fps),
            "-i",
            "pipe:0",
            "-an",
            "-sn",
            "-dn",
            "-c:v",
            codec,
            "-pix_fmt",
            ENCODE_PIX_FMT,
            "-color_range",
            "tv",
            "-crf",
            str(int(crf)),
            "-preset",
            preset,
            "-f",
            "matroska",
            str(output),
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        self._stderr_thread = threading.Thread(
            target=_drain_stderr, args=(self.process.stderr, self._stderr_chunks), daemon=True
        )
        self._stderr_thread.start()
        self._finished = False

    def write_frame(self, data: bytes) -> None:
        if self._finished:
            raise RuntimeError("Cannot write to a closed encoder")
        if len(data) != self.frame_size:
            raise ValueError(f"Expected {self.frame_size} bytes, got {len(data)}")
        try:
            self.process.stdin.write(data)
        except (BrokenPipeError, OSError) as exc:
            self._finished = True
            raise RuntimeError(
                f"FFmpeg encoder stopped while writing: {_stderr_text(self._stderr_chunks)}"
            ) from exc

    def close(self) -> None:
        try:
            if self.process.stdin is not None:
                self.process.stdin.close()
        except (BrokenPipeError, OSError):
            # The encoder may already have exited after a fatal error. Wait and
            # report its actual status below rather than hiding that error.
            pass
        try:
            return_code = self.process.wait(timeout=300)
        except subprocess.TimeoutExpired as exc:
            self.abort()
            raise RuntimeError("FFmpeg encoder did not exit within 300 seconds") from exc
        self._stderr_thread.join(timeout=5)
        self._finished = True
        if return_code != 0:
            raise RuntimeError(
                f"FFmpeg encoder exited with {return_code}: {_stderr_text(self._stderr_chunks)}"
            )

    def abort(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        for stream in (self.process.stdin, self.process.stdout, self.process.stderr):
            if stream is not None:
                try:
                    stream.close()
                except Exception:
                    pass
        self._finished = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            self.abort()


def run_ffmpeg(command: list[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    """Run an FFmpeg command and raise a useful error on failure."""

    executable = _require_ffmpeg()
    result = subprocess.run(
        [executable, *command], capture_output=True, text=True, check=False, timeout=timeout
    )
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg command failed ({result.returncode}): "
            f"{result.stderr.strip() or result.stdout.strip()}"
        )
    return result


def mux_with_original(
    video_path: str | os.PathLike[str],
    original_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    include_subtitles: bool = True,
) -> None:
    """Copy the new video and original audio/subtitles/metadata without re-encoding."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(video_path),
        "-i",
        str(original_path),
        "-map",
        "0:v:0",
        "-map",
        "1:a?",
    ]
    if include_subtitles:
        command += ["-map", "1:s?"]
    command += [
        "-c:v",
        "copy",
        "-color_range",
        "tv",
        "-c:a",
        "copy",
        "-map_metadata",
        "1",
        "-map_chapters",
        "1",
    ]
    if include_subtitles:
        command += ["-c:s", "copy"]
    command += [str(output)]
    run_ffmpeg(command)
