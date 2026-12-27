"""Keyframe-aligned chunking, resume markers, and lossless concatenation."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from .ffmpeg_io import run_ffmpeg


@dataclass(frozen=True)
class Job:
    source: Path
    output: Path
    marker: Path
    signature: str = ""


def compute_signature(
    input_path: str | os.PathLike[str], chunk_seconds: float = 0, settings: dict | None = None
) -> str:
    """Identify the input and settings for safe resume validation."""

    path = Path(input_path).resolve()
    stat = path.stat()
    payload = {
        "input": str(path),
        "size": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
        "chunk_seconds": float(chunk_seconds),
        "settings": settings or {},
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def default_work_dir(output_path: str | os.PathLike[str]) -> Path:
    output = Path(output_path)
    return output.parent / f".{output.stem}.tempo-upscale"


def split_video(
    input_path: str | os.PathLike[str],
    work_dir: Path,
    seconds: float,
    resume: bool = False,
    signature: str | None = None,
) -> list[Path]:
    """Split video-only chunks at keyframes using FFmpeg's segment muxer.

    When a signature is supplied, a resume reuses chunks only if the source
    manifest matches and every expected chunk still exists.
    """

    chunk_dir = work_dir / "source_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = work_dir / "source_manifest.json"
    existing = sorted(chunk_dir.glob("chunk_*.mkv"))
    if existing and resume:
        if signature is None:
            return existing
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            expected = manifest.get("chunks", [])
            manifest_matches = manifest.get("signature") == signature
            complete = bool(expected) and all((chunk_dir / name).exists() for name in expected)
        except (OSError, json.JSONDecodeError):
            manifest_matches = False
            complete = False
        if manifest_matches and complete:
            expected_paths = [chunk_dir / name for name in expected]
            for path in existing:
                if path not in expected_paths:
                    path.unlink()
            return expected_paths
        # A changed input or interrupted split must not leave stale chunks.
        for path in existing:
            path.unlink()
    elif existing:
        for path in existing:
            path.unlink()
    pattern = chunk_dir / "chunk_%04d.mkv"
    run_ffmpeg(
        [
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(input_path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-c",
            "copy",
            "-f",
            "segment",
            "-segment_time",
            str(float(seconds)),
            "-reset_timestamps",
            "1",
            str(pattern),
        ]
    )
    chunks = sorted(chunk_dir.glob("chunk_*.mkv"))
    if not chunks:
        raise RuntimeError("FFmpeg did not produce any source chunks")
    if signature is not None:
        manifest_path.write_text(
            json.dumps(
                {"signature": signature, "chunks": [path.name for path in chunks]},
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
    return chunks


def make_jobs(
    input_path: str | os.PathLike[str],
    work_dir: Path,
    chunk_seconds: float,
    signature: str = "",
) -> list[Job]:
    """Create source/output/marker paths for all chunks without processing them."""

    if chunk_seconds > 0:
        # The caller has already split or reused the source chunks.
        sources = sorted((work_dir / "source_chunks").glob("chunk_*.mkv"))
    else:
        sources = [Path(input_path)]
    if not sources:
        raise RuntimeError("No source chunks are available")
    up_dir = work_dir / "upscaled"
    up_dir.mkdir(parents=True, exist_ok=True)
    jobs: list[Job] = []
    for source in sources:
        output = up_dir / f"{source.stem}_up.mkv"
        marker = output.with_name(output.name + ".done")
        jobs.append(Job(source=source, output=output, marker=marker, signature=signature))
    return jobs


def is_complete(job: Job) -> bool:
    if not job.output.exists() or not job.marker.exists():
        return False
    try:
        payload = json.loads(job.marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if payload.get("output") != str(job.output) or payload.get("complete") is not True:
        return False
    return not job.signature or payload.get("signature") == job.signature


def mark_complete(job: Job, report: dict[str, object]) -> None:
    payload = dict(report)
    payload.update({"output": str(job.output), "complete": True, "signature": job.signature})
    job.marker.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def write_concat_list(inputs: list[Path], list_path: Path) -> None:
    """Write an FFmpeg concat-demuxer list with absolute paths."""

    lines = []
    for path in inputs:
        absolute = str(path.resolve())
        # Concat uses single-quoted file entries; escape embedded quotes.
        escaped = absolute.replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def concat_videos(inputs: list[Path], output_path: Path, work_dir: Path) -> Path:
    """Losslessly concatenate equally encoded video-only chunks."""

    if len(inputs) == 1:
        return inputs[0]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    list_path = work_dir / "concat.txt"
    write_concat_list(inputs, list_path)
    run_ffmpeg(
        [
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            "-avoid_negative_ts",
            "make_zero",
            str(output_path),
        ]
    )
    return output_path


def cleanup_work_dir(work_dir: Path) -> None:
    """Remove known tool-generated entries without deleting unrelated files."""

    if not work_dir.exists():
        return
    for name in ("source_chunks", "upscaled"):
        path = work_dir / name
        if path.exists():
            shutil.rmtree(path)
    for name in ("concat.txt", "source_manifest.json", "joined.mkv"):
        path = work_dir / name
        if path.exists():
            path.unlink()
    try:
        work_dir.rmdir()
    except OSError:
        # A custom work directory may contain user files; leave those intact.
        pass
