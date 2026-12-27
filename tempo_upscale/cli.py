"""Command-line interface for TEMPO-UPSCALE."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import (
    DEFAULT_CHUNK_SECONDS,
    DEFAULT_CRF,
    DEFAULT_PRESET,
    DEFAULT_VIDEO_CODEC,
)
from .chunker import (
    cleanup_work_dir,
    concat_videos,
    compute_signature,
    default_work_dir,
    is_complete,
    make_jobs,
    mark_complete,
    split_video,
)
from .ffmpeg_io import find_ffmpeg, mux_with_original
from .probe import build_probe_report, find_ffprobe, probe_file, probe_media
from .version import __version__


def _python_dependencies() -> dict[str, object]:
    result: dict[str, object] = {"numpy": None, "cv2": None, "dis": False}
    try:
        import numpy

        result["numpy"] = numpy.__version__
    except ImportError:
        pass
    try:
        import cv2

        result["cv2"] = cv2.__version__
        result["dis"] = hasattr(cv2, "DISOpticalFlow_create")
    except ImportError:
        pass
    return result


def _choose_tier(requested: str) -> int:
    if requested in ("1", "python"):
        deps = _python_dependencies()
        if not deps["numpy"] or not deps["cv2"] or not deps["dis"]:
            raise RuntimeError("Tier 1 requires numpy and opencv-python-headless with DIS support")
        return 1
    if requested in ("2", "ffmpeg"):
        return 2
    deps = _python_dependencies()
    return 1 if deps["numpy"] and deps["cv2"] and deps["dis"] else 2


def _print_probe(report: dict[str, object], as_json: bool) -> None:
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
        return
    print(f"Input: {report.get('input', 'synthetic metadata')}")
    print(
        f"Source: {report['width']}x{report['height']}  fps={report['fps']:.3f}  "
        f"frames={report['frames']}  duration={report['duration_seconds']:.3f}s"
    )
    print(
        f"Target: {report['target']} ({report['target_width']}x{report['target_height']})  "
        f"rungs={report['requested_rungs']}  recommended={report['recommended_target']} "
        f"({report['recommended_rungs']} rung(s))"
    )
    if report.get("est_seconds") is not None:
        print(
            f"Estimate: {report['est_seconds']:.1f}s typical, "
            f"{report['worst_case_seconds']:.1f}s worst case; "
            f"output ~{report['est_disk_gb']:.2f} GB"
        )
    else:
        print("Estimate: frame count unknown; runtime unavailable")
    for warning in report.get("warnings", []):
        print(f"WARNING: {warning}", file=sys.stderr)
    if report.get("rungs"):
        print("Ladder:")
        for rung in report["rungs"]:
            print(
                f"  +{rung['rung']}: {rung['width']}x{rung['height']} "
                f"({rung['scale']:.3f}x)"
            )


def _selfcheck(as_json: bool = False) -> dict[str, object]:
    deps = _python_dependencies()
    ffmpeg = find_ffmpeg()
    ffprobe = find_ffprobe()
    encoders: list[str] = []
    if ffmpeg:
        import subprocess

        result = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"], capture_output=True, text=True, check=False
        )
        if result.returncode == 0:
            encoders = [
                line.split()[1]
                for line in result.stdout.splitlines()
                if len(line.split()) >= 2 and line.split()[1] in ("libx265", "libx264", "libvpx-vp9")
            ]
    report: dict[str, object] = {
        "version": __version__,
        "python": sys.version.split()[0],
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "numpy": deps["numpy"],
        "opencv": deps["cv2"],
        "dis_optical_flow": deps["dis"],
        "encoders": encoders,
        "tier1_available": bool(deps["numpy"] and deps["cv2"] and deps["dis"]),
        "tier2_available": bool(ffmpeg and ffprobe),
    }
    if as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(f"TEMPO-UPSCALE {__version__}")
        print(f"Python: {report['python']}")
        print(f"ffmpeg: {ffmpeg or 'NOT FOUND'}")
        print(f"ffprobe: {ffprobe or 'NOT FOUND'}")
        print(f"numpy: {deps['numpy'] or 'NOT FOUND'}")
        print(f"OpenCV: {deps['cv2'] or 'NOT FOUND'}")
        print(f"DIS optical flow: {'yes' if deps['dis'] else 'no'}")
        print(f"Tier 1 (Python/OpenCV): {'available' if report['tier1_available'] else 'unavailable'}")
        print(f"Tier 2 (pure FFmpeg): {'available' if report['tier2_available'] else 'unavailable'}")
        if ffmpeg and "libx265" not in encoders:
            print("WARNING: libx265 was not advertised; use --codec with a 10-bit-capable encoder")
    return report


def _progress_printer(enabled: bool):
    last = [-1]

    def callback(done: int, total: int | None) -> None:
        if not enabled:
            return
        if done - last[0] >= 30 or (total is not None and done == total):
            last[0] = done
            total_text = str(total) if total is not None else "?"
            print(f"\r  frame {done}/{total_text}", end="", file=sys.stderr, flush=True)

    return callback


def _upscale(args: argparse.Namespace) -> int:
    input_path = Path(args.input).expanduser().resolve()
    output_path = Path(args.output).expanduser().resolve()
    if not input_path.exists():
        raise RuntimeError(f"Input does not exist: {input_path}")
    if input_path == output_path:
        raise RuntimeError("Input and output must be different files")
    if output_path.exists() and not args.overwrite:
        raise RuntimeError(f"Output exists: {output_path}; pass --overwrite to replace it")
    if args.chunk < 0:
        raise RuntimeError("--chunk cannot be negative; use 0 to disable chunking")
    tier = _choose_tier(args.tier)
    metadata = probe_media(input_path)
    report = build_probe_report(metadata, target=args.target, tier=f"tier{tier}")
    report["input"] = str(input_path)
    if args.dry_run:
        report["dry_run"] = True
        _print_probe(report, args.json)
        return 0

    work_dir = (
        Path(args.work_dir).expanduser().resolve()
        if args.work_dir
        else default_work_dir(output_path).resolve()
    )
    if work_dir.exists() and not args.resume:
        raise RuntimeError(
            f"Work directory already exists: {work_dir}; use --resume or choose --work-dir"
        )
    work_dir.mkdir(parents=True, exist_ok=True)
    settings = {
        "target": report["target"],
        "target_width": report["target_width"],
        "target_height": report["target_height"],
        "quality": args.quality,
        "tier": tier,
        "codec": args.codec,
        "crf": args.crf,
        "preset": args.preset,
    }
    job_signature = compute_signature(input_path, args.chunk, settings)
    if args.chunk > 0:
        source_signature = compute_signature(input_path, args.chunk)
        split_video(
            input_path,
            work_dir,
            args.chunk,
            resume=args.resume,
            signature=source_signature,
        )
    jobs = make_jobs(input_path, work_dir, args.chunk, signature=job_signature)
    if args.json:
        print(
            f"Prepared {len(jobs)} chunk(s) in {work_dir}", file=sys.stderr
        )
    else:
        print(f"Prepared {len(jobs)} chunk(s) in {work_dir}")

    progress = _progress_printer(not args.json)
    for number, job in enumerate(jobs, start=1):
        if args.resume and is_complete(job):
            if not args.json:
                print(f"[{number}/{len(jobs)}] skipping completed {job.output.name}")
            continue
        if not args.json:
            print(f"[{number}/{len(jobs)}] processing {job.source.name}")
        if tier == 1:
            from .pipeline import upscale_video

            result = upscale_video(
                job.source,
                job.output,
                target=args.target,
                quality=args.quality,
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
                progress_callback=progress,
            )
        else:
            from .ffmpeg_fallback import upscale_ffmpeg

            result = upscale_ffmpeg(
                job.source,
                job.output,
                target=args.target,
                quality=args.quality,
                codec=args.codec,
                crf=args.crf,
                preset=args.preset,
            )
        mark_complete(job, result)
        if not args.json:
            print()

    upscaled = [job.output for job in jobs]
    joined = work_dir / "joined.mkv"
    joined = concat_videos(upscaled, joined, work_dir)
    mux_with_original(joined, input_path, output_path, include_subtitles=not args.no_subtitles)
    if not args.keep_work and work_dir not in output_path.parents:
        cleanup_work_dir(work_dir)
    result_payload = {
        "output": str(output_path),
        "input": str(input_path),
        "tier": tier,
        "chunks": len(jobs),
        "target": report["target"],
        "target_width": report["target_width"],
        "target_height": report["target_height"],
        "probe": report,
    }
    if args.json:
        print(json.dumps(result_payload, indent=2, sort_keys=True))
    else:
        print(f"Done: {output_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tempo-upscale",
        description="CPU-only TEMPO-IBP video upscaler with a pure-FFmpeg fallback",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    probe_parser = subparsers.add_parser("probe", help="Preflight resolution, runtime, and disk estimates")
    probe_parser.add_argument("input")
    probe_parser.add_argument("--target", default="auto")
    probe_parser.add_argument("--tier", default="auto", choices=("auto", "1", "2"))
    probe_parser.add_argument("--json", action="store_true")

    upscale_parser = subparsers.add_parser("upscale", help="Upscale a video with streaming/chunk resume")
    upscale_parser.add_argument("input")
    upscale_parser.add_argument("-o", "--output", required=True)
    upscale_parser.add_argument("--target", default="auto", help="auto, 720p, 1080p, 4k, 8k, or a numeric height")
    upscale_parser.add_argument("--quality", default="balanced", choices=("fast", "balanced", "max"))
    upscale_parser.add_argument("--tier", default="auto", choices=("auto", "1", "2"))
    upscale_parser.add_argument("--chunk", type=float, default=DEFAULT_CHUNK_SECONDS, help="seconds per keyframe chunk; 0 disables chunking")
    upscale_parser.add_argument("--resume", action="store_true")
    upscale_parser.add_argument("--work-dir")
    ups = upscale_parser
    ups.add_argument("--keep-work", action="store_true")
    ups.add_argument("--no-subtitles", action="store_true")
    ups.add_argument("--overwrite", action="store_true")
    ups.add_argument("--dry-run", action="store_true")
    ups.add_argument("--json", action="store_true")
    ups.add_argument("--codec", default=DEFAULT_VIDEO_CODEC)
    ups.add_argument("--crf", type=int, default=DEFAULT_CRF)
    ups.add_argument("--preset", default=DEFAULT_PRESET)

    selfcheck_parser = subparsers.add_parser("selfcheck", help="Check FFmpeg, OpenCV, DIS, and encoder availability")
    selfcheck_parser.add_argument("--json", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "probe":
            tier = _choose_tier(args.tier)
            report = probe_file(args.input, target=args.target, tier=f"tier{tier}")
            _print_probe(report, args.json)
            return 0
        if args.command == "upscale":
            return _upscale(args)
        if args.command == "selfcheck":
            _selfcheck(args.json)
            return 0
        parser.error("Unknown command")
    except Exception as exc:
        if os.environ.get("TEMPO_DEBUG"):
            raise
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
