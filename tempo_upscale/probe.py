"""ffprobe preflight and conservative CPU/disk estimates.

The estimation code is deliberately separate from ffprobe so it can be unit
tested with synthetic metadata and without any media file or executable.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from typing import Mapping

from .config import Ladder, build_ladder, target_label


# These are intentionally rough, conservative planning numbers, not benchmarks.
# They are exposed in the JSON as ``estimate_basis`` so agents can make a decision.
CPU_PIXEL_OPS_PER_SECOND = 5.0e7
OUTPUT_BITS_PER_PIXEL = 0.06


def _number(value, default=0.0) -> float:
    try:
        if value is None or str(value).upper() == "N/A":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


def _integer(value, default=0) -> int:
    try:
        if value is None or str(value).upper() == "N/A":
            return default
        return int(float(value))
    except (TypeError, ValueError):
        return default


def parse_frame_rate(value) -> float:
    """Parse an ffprobe rational frame rate such as ``30000/1001``."""

    if not value:
        return 0.0
    try:
        rate = float(Fraction(str(value)))
        return rate if math.isfinite(rate) and rate > 0 else 0.0
    except (ValueError, ZeroDivisionError):
        return _number(value, 0.0)


def find_ffprobe() -> str | None:
    return os.environ.get("FFPROBE_BINARY") or shutil.which("ffprobe")


def probe_media(path: str | os.PathLike[str]) -> dict[str, object]:
    """Run ffprobe and return normalized metadata for one video stream."""

    executable = find_ffprobe()
    if not executable:
        raise RuntimeError(
            "ffprobe was not found. Install FFmpeg or set FFPROBE_BINARY to its path."
        )
    command = [
        executable,
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,pix_fmt,r_frame_rate,avg_frame_rate,duration,bit_rate,nb_frames,codec_name,color_range:format=duration,bit_rate,size:stream_side_data=rotation",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr.strip() or result.stdout.strip()}")
    try:
        payload = json.loads(result.stdout)
        stream = payload["streams"][0]
    except (json.JSONDecodeError, KeyError, IndexError) as exc:
        raise RuntimeError(f"Could not parse ffprobe output: {result.stdout[:500]}") from exc
    format_info = payload.get("format", {})
    fps = parse_frame_rate(stream.get("avg_frame_rate")) or parse_frame_rate(
        stream.get("r_frame_rate")
    )
    duration = _number(stream.get("duration"), _number(format_info.get("duration"), 0.0))
    frames = _integer(stream.get("nb_frames"), 0)
    if frames <= 0 and duration > 0 and fps > 0:
        frames = int(round(duration * fps))
    bit_rate = _integer(stream.get("bit_rate"), _integer(format_info.get("bit_rate"), 0))
    coded_width = _integer(stream.get("width"), 0)
    coded_height = _integer(stream.get("height"), 0)
    rotation = 0.0
    for side_data in stream.get("side_data_list", []):
        if "rotation" in side_data:
            rotation = _number(side_data.get("rotation"), 0.0)
            break
    # FFmpeg autorotates by default. Probe in display coordinates so the raw
    # pipe dimensions match the frames produced by the decoder.
    width, height = coded_width, coded_height
    if abs(rotation) % 180 == 90:
        width, height = coded_height, coded_width
    return {
        "width": width,
        "height": height,
        "coded_width": coded_width,
        "coded_height": coded_height,
        "rotation": rotation,
        "pix_fmt": stream.get("pix_fmt") or "unknown",
        "codec_name": stream.get("codec_name") or "unknown",
        "color_range": stream.get("color_range") or "unknown",
        "fps": fps,
        "fps_text": stream.get("avg_frame_rate") or stream.get("r_frame_rate") or "unknown",
        "duration_seconds": duration,
        "frames": frames,
        "bit_rate": bit_rate,
        "file_size_bytes": _integer(format_info.get("size"), 0),
    }


def _estimate(ladder: Ladder, fps: float, duration: float, frames: int) -> dict[str, object]:
    rung_count = len(ladder)
    if frames > 0:
        work_per_frame = ladder.target_pixels * (2 * rung_count + 1) + ladder.source_pixels * 20
        estimated_seconds = frames * work_per_frame / CPU_PIXEL_OPS_PER_SECOND
    else:
        estimated_seconds = None
    if fps > 0:
        bitrate_mbps = ladder.target_pixels * fps * OUTPUT_BITS_PER_PIXEL / 1.0e6
        bitrate_mbps = min(250.0, max(1.0, bitrate_mbps))
    else:
        bitrate_mbps = 10.0
    output_gb = bitrate_mbps / 8.0 * duration / 1000.0 if duration > 0 else None
    return {
        "est_seconds": estimated_seconds,
        "worst_case_seconds": estimated_seconds * 4.0 if estimated_seconds is not None else None,
        "est_output_bitrate_mbps": bitrate_mbps,
        "est_disk_gb": output_gb,
        # Work files can contain source chunks plus two encoded copies.
        "est_work_disk_gb": (output_gb * 2.0 if output_gb is not None else None),
    }


def build_probe_report(
    metadata: Mapping[str, object], target: str | int | None = "auto", tier: str = "auto"
) -> dict[str, object]:
    """Build a JSON-serializable preflight report from normalized metadata."""

    width = _integer(metadata.get("width"), 0)
    height = _integer(metadata.get("height"), 0)
    if width <= 0 or height <= 0:
        raise ValueError("Metadata must contain positive width and height")
    fps = _number(metadata.get("fps"), 0.0)
    duration = _number(metadata.get("duration_seconds"), 0.0)
    frames = _integer(metadata.get("frames"), 0)
    ladder = build_ladder(width, height, target)
    requested_rungs = len(ladder)
    # A conservative CPU recommendation: at most two rungs unless the caller
    # explicitly chooses a larger target. The requested estimate is still given.
    recommended_rungs = min(requested_rungs, 2)
    if recommended_rungs:
        recommended_height = ladder.rungs[recommended_rungs - 1].height
    else:
        recommended_height = height
    estimates = _estimate(ladder, fps, duration, frames)
    warnings: list[str] = []
    if requested_rungs > 2:
        warnings.append(
            f"Requested {requested_rungs} rungs; a conservative CPU recommendation is "
            f"{recommended_rungs} rung(s) up to {target_label(recommended_height)}."
        )
    if width % 2 or height % 2:
        warnings.append("4:2:0 processing requires even source dimensions.")
    rotation = _number(metadata.get("rotation"), 0.0)
    if abs(rotation) % 180 == 90:
        warnings.append(f"Display rotation {rotation:g} degrees is applied before scaling.")
    if frames <= 0:
        warnings.append("Frame count is unknown; runtime estimate is unavailable.")
    if fps > 60 and ladder.target_pixels > 8_000_000:
        warnings.append("High frame rate and high target resolution may be very slow on CPU.")
    pix_fmt = str(metadata.get("pix_fmt", "")).lower()
    source_bit_depth = 8
    for candidate, tokens in (
        (16, ("16le", "p016", "p16")),
        (14, ("14le", "p014", "p14")),
        (12, ("12le", "p012", "p12")),
        (10, ("10le", "p010", "p10")),
    ):
        if any(token in pix_fmt for token in tokens):
            source_bit_depth = candidate
            break
    if source_bit_depth > 10:
        warnings.append("Source bit depth above 10 is converted to 10-bit by FFmpeg.")
    report: dict[str, object] = {
        "width": width,
        "height": height,
        "source_pix_fmt": metadata.get("pix_fmt", "unknown"),
        "source_codec": metadata.get("codec_name", "unknown"),
        "source_color_range": metadata.get("color_range", "unknown"),
        "rotation": rotation,
        "source_bit_rate": _integer(metadata.get("bit_rate"), 0),
        "fps": fps,
        "duration_seconds": duration,
        "frames": frames,
        "target": target_label(ladder.target_height),
        "target_width": ladder.target_width,
        "target_height": ladder.target_height,
        "requested_rungs": requested_rungs,
        "recommended_rungs": recommended_rungs,
        "recommended_target": target_label(recommended_height),
        "rungs": [
            {"rung": rung.index, "width": rung.width, "height": rung.height, "scale": rung.scale}
            for rung in ladder.rungs
        ],
        "tier": tier,
        "estimate_basis": (
            "Heuristic CPU/disk planning only; not a benchmark. "
            f"Assumes {CPU_PIXEL_OPS_PER_SECOND:.1e} pixel-ops/s and "
            f"{OUTPUT_BITS_PER_PIXEL} output bits/pixel."
        ),
        "warnings": warnings,
    }
    report.update(estimates)
    # Include source size in the work estimate when available.
    source_bytes = _integer(metadata.get("file_size_bytes"), 0)
    if source_bytes > 0 and report.get("est_disk_gb") is not None:
        report["est_work_disk_gb"] = source_bytes / 1.0e9 + 2.0 * float(report["est_disk_gb"])
    return report


def probe_file(
    path: str | os.PathLike[str], target: str | int | None = "auto", tier: str = "auto"
) -> dict[str, object]:
    """Probe a file and return the complete preflight report."""

    metadata = probe_media(path)
    report = build_probe_report(metadata, target=target, tier=tier)
    report["input"] = str(Path(path))
    report["ffprobe"] = find_ffprobe()
    return report
