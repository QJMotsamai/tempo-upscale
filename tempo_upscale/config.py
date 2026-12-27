"""Resolution ladder, targets, and quality presets.

This module intentionally uses only the Python standard library so that
``probe`` and the pure-FFmpeg fallback work without NumPy or OpenCV.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple


TARGET_HEIGHTS: Mapping[str, int] = {
    "360p": 360,
    "720p": 720,
    "1080p": 1080,
    "1440p": 1440,
    "1800p": 1800,
    "2160p": 2160,
    "4k": 2160,
    "5k": 2880,
    "6k": 3240,
    "8k": 4320,
}

MAX_TARGET_HEIGHT = 4320
DEFAULT_CHUNK_SECONDS = 10
DEFAULT_CRF = 18
DEFAULT_PRESET = "medium"
DEFAULT_VIDEO_CODEC = "libx265"


@dataclass(frozen=True)
class Rung:
    """One output resolution in the progressive ladder."""

    index: int
    width: int
    height: int
    scale: float


@dataclass(frozen=True)
class Ladder:
    """A source resolution and the rungs needed to reach a target."""

    source_width: int
    source_height: int
    target_height: int
    rungs: Tuple[Rung, ...]

    @property
    def target_width(self) -> int:
        if self.rungs:
            return self.rungs[-1].width
        return self.source_width

    @property
    def target_pixels(self) -> int:
        return self.target_width * self.target_height

    @property
    def source_pixels(self) -> int:
        return self.source_width * self.source_height

    def __len__(self) -> int:
        return len(self.rungs)


QUALITY_PRESETS: Mapping[str, Mapping[str, object]] = {
    "fast": {
        "dis_preset": "fast",
        "ibp_iterations": 2,
        "ibp_gain": 0.35,
        "cas_amount": 0.15,
        "denoise_strength": 0.20,
    },
    "balanced": {
        "dis_preset": "fast",
        "ibp_iterations": 3,
        "ibp_gain": 0.45,
        "cas_amount": 0.25,
        "denoise_strength": 0.30,
    },
    "max": {
        "dis_preset": "medium",
        "ibp_iterations": 4,
        "ibp_gain": 0.50,
        "cas_amount": 0.35,
        "denoise_strength": 0.35,
    },
}


def round_even(value: float) -> int:
    """Round to the nearest even integer, with a minimum of two."""

    rounded = int(round(value / 2.0) * 2)
    return max(2, rounded)


def target_label(height: int) -> str:
    """Return a familiar label when possible, otherwise a pixel height."""

    preferred = {
        360: "360p",
        720: "720p",
        1080: "1080p",
        1440: "1440p",
        1800: "1800p",
        2160: "2160p",
        2880: "5k",
        3240: "6k",
        4320: "8k",
    }
    return preferred.get(height, f"{height}p")


def parse_target_height(target: str | int | None, source_height: int) -> int:
    """Resolve a CLI target to a pixel height.

    ``auto`` means one +360 pixel rung, capped at 8K. Presets such as
    ``1080p``, ``4k`` and ``8k`` are accepted, as is a numeric height such as
    ``900`` or ``900p``.
    """

    if target is None:
        target = "auto"
    text = str(target).strip().lower()
    if text in ("", "auto"):
        height = min(source_height + 360, MAX_TARGET_HEIGHT)
    elif text in TARGET_HEIGHTS:
        height = TARGET_HEIGHTS[text]
    else:
        numeric = text[:-1] if text.endswith("p") else text
        try:
            height = int(numeric)
        except ValueError as exc:
            choices = ", ".join(TARGET_HEIGHTS)
            raise ValueError(
                f"Unknown target {target!r}. Use auto, a numeric height, or one of: {choices}"
            ) from exc
    if height <= 0:
        raise ValueError("Target height must be positive")
    if height > MAX_TARGET_HEIGHT:
        raise ValueError(f"Target height {height} exceeds the 8K ceiling of {MAX_TARGET_HEIGHT}")
    if height < source_height:
        raise ValueError(
            f"Target height {height} is below the source height {source_height}; "
            "this tool only upscales"
        )
    return height


def build_ladder(source_width: int, source_height: int, target: str | int | None = None) -> Ladder:
    """Build the +360 progressive ladder for a source and target.

    Intermediate heights advance by 360 pixels. The final rung is the exact
    requested target, so a non-standard target never overshoots it. Widths are
    aspect-ratio preserving and rounded to even integers for 4:2:0 output.
    """

    if source_width <= 0 or source_height <= 0:
        raise ValueError("Source dimensions must be positive")
    target_height = parse_target_height(target, source_height)
    if target_height == source_height:
        return Ladder(source_width, source_height, target_height, ())

    heights: list[int] = []
    current = source_height
    while current + 360 < target_height:
        current += 360
        heights.append(current)
    heights.append(target_height)

    rungs: list[Rung] = []
    previous_height = source_height
    for index, height in enumerate(heights, start=1):
        width = round_even(source_width * height / source_height)
        rungs.append(
            Rung(
                index=index,
                width=width,
                height=height,
                scale=height / previous_height,
            )
        )
        previous_height = height
    return Ladder(source_width, source_height, target_height, tuple(rungs))


def get_quality_preset(name: str) -> dict[str, object]:
    """Return a mutable copy of a named quality preset."""

    key = name.strip().lower()
    if key not in QUALITY_PRESETS:
        raise ValueError(f"Unknown quality {name!r}; choose fast, balanced, or max")
    return dict(QUALITY_PRESETS[key])
