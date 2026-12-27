"""Tier 2: pure-FFmpeg CPU fallback with no NumPy/OpenCV runtime dependency."""

from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from pathlib import Path

from .config import build_ladder, get_quality_preset
from .ffmpeg_io import find_ffmpeg, run_ffmpeg
from .probe import probe_media


@lru_cache(maxsize=1)
def available_filters() -> frozenset[str]:
    """Return filter names advertised by the local FFmpeg build."""

    executable = find_ffmpeg()
    if not executable:
        return frozenset()
    result = subprocess.run(
        [executable, "-hide_banner", "-filters"], capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        return frozenset()
    names: set[str] = set()
    for line in result.stdout.splitlines():
        parts = line.split()
        if (
            len(parts) >= 2
            and parts[1].isidentifier()
            and parts[0]
            and all(character in "TSD.C|" for character in parts[0])
        ):
            names.add(parts[1])
    return frozenset(names)


def build_filtergraph(ladder, quality: str = "balanced", filters=None) -> str:
    """Build a stepped spline/CAS/unsharp graph, skipping unavailable filters."""

    preset = get_quality_preset(quality)
    available = available_filters() if filters is None else frozenset(filters)
    steps = ["scale=in_range=auto:out_range=limited", "format=yuv444p"]
    if "deblock" in available:
        steps.append("deblock=filter=weak:block=8:planes=1")
    if "hqdn3d" in available:
        # Light settings: enough to avoid upscaling compression noise without
        # turning motion into obvious trails.
        steps.append("hqdn3d=2:1.5:3:2.25")
    cas_amount = float(preset.get("cas_amount", 0.25))
    for rung in ladder.rungs:
        steps.append(f"scale={rung.width}:{rung.height}:flags=spline")
        if "cas" in available:
            steps.append(f"cas=strength={cas_amount * 0.5:.3f}:planes=1")
    if "unsharp" in available:
        steps.append("unsharp=5:5:0.30:5:5:0.0")
    steps.append("format=yuv420p10le")
    if "noise" in available:
        # Very subtle temporal/uniform dithering; Tier 1 can use an edge mask.
        steps.append("noise=alls=1:allf=t+u")
    return ",".join(steps)


def upscale_ffmpeg(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    target: str | int | None = "auto",
    quality: str = "balanced",
    codec: str = "libx265",
    crf: int = 18,
    preset: str = "medium",
) -> dict[str, object]:
    """Run the complete Tier 2 fallback as one FFmpeg command."""

    metadata = probe_media(input_path)
    width = int(metadata["width"])
    height = int(metadata["height"])
    fps = float(metadata["fps"])
    if width % 2 or height % 2:
        raise ValueError("The 4:2:0 fallback requires even source dimensions")
    if fps <= 0:
        raise ValueError("Could not determine a positive source frame rate")
    ladder = build_ladder(width, height, target)
    graph = build_filtergraph(ladder, quality=quality)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    command = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-autorotate",
        "-i",
        str(input_path),
        "-vf",
        graph,
        "-an",
        "-sn",
        "-dn",
        "-c:v",
        codec,
        "-pix_fmt",
        "yuv420p10le",
        "-color_range",
        "tv",
        "-crf",
        str(int(crf)),
        "-preset",
        preset,
        "-f",
        "matroska",
        str(output_path),
    ]
    run_ffmpeg(command)
    return {
        "input": str(input_path),
        "output": str(output_path),
        "target_width": ladder.target_width,
        "target_height": ladder.target_height,
        "rungs": len(ladder),
        "tier": 2,
        "filtergraph": graph,
    }
