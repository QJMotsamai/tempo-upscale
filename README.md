# TEMPO-UPSCALE

CPU-only, deterministic video upscaling with **TEMPO-IBP**: temporal sub-pixel
fusion (Drizzle), source-anchored iterative back-projection (IBP), and a
progressive `+360p` ladder. It uses classical signal processing only—no GPU,
no model weights, and no generative texture invention.

## What it does

- Runs expensive temporal fusion on the **luma plane only**, at the first rung.
- Aligns a 3–5 frame window with CPU DIS optical flow and photometric
  consistency weights, so moving objects are less likely to ghost.
- Anchors every rung back to the pre-restored source frame, preventing drift
  across a long resolution ladder.
- Uses edge-guided Lanczos refinement and contrast-adaptive sharpening on later
  rungs, followed by deterministic, subtle 10-bit dithering.
- Streams frames through FFmpeg with a small sliding window; RAM does not grow
  with video duration.
- Can split long videos into keyframe-aligned chunks, resume completed chunks,
  concatenate without re-encoding, and copy original audio/metadata.

## Honest limits

A completely static 360p frame contains no information for unreadable small
text that is not already in its pixels. TEMPO-IBP can clean compression blocks,
reduce mosquito noise, render edges cleanly, prevent banding/jaggies, and fuse
real sub-pixel detail when motion provides it. It cannot invent missing text or
texture. The pure-FFmpeg fallback does not perform optical-flow Drizzle or IBP;
it is a compatibility path, not an equivalent quality mode.

High targets are expensive. 8K has 144× as many pixels as 360p. Use `probe
--json`, start with `auto` or `720p`/`1080p`, and respect the reported time and
disk estimates. The estimates are conservative heuristics, not benchmarks.

## Install

Requirements: Python 3.10+, FFmpeg **and** ffprobe on `PATH`, and a 10-bit
capable encoder such as `libx265`.

```bash
python -m pip install -e .
# or, for a minimal environment:
python -m pip install numpy opencv-python-headless
```

The install registers the cross-platform `tempo-upscale` command. From a source
checkout without installing, use `bin/tempo-upscale` (POSIX) or
`bin/tempo-upscale.bat` (Windows).

Check the environment:

```bash
tempo-upscale selfcheck
```

If FFmpeg is installed in a non-standard location, set `FFMPEG_BINARY` and
`FFPROBE_BINARY` to the executable paths. The source-checkout POSIX shim also
honors `PYTHON` for the interpreter.

## Quick start

```bash
# Preflight: resolution, rungs, runtime/disk estimates, and warnings.
tempo-upscale probe examples/demo_input.mp4 --target 720p --json

# One streaming pass; no chunking for this tiny demo.
tempo-upscale upscale examples/demo_input.mp4 \
  -o demo_720p.mkv --target 720p --chunk 0 --no-subtitles
```

For a long video, use keyframe chunks and resume after an interruption:

```bash
tempo-upscale upscale input.mp4 -o output.mkv \
  --target 1080p --chunk 10
# If the command is interrupted, repeat with:
tempo-upscale upscale input.mp4 -o output.mkv \
  --target 1080p --chunk 10 --resume
```

The default work directory is `.<output-stem>.tempo-upscale` beside the output.
A failed run leaves its `.done` markers for resume. Successful runs remove the
work directory unless `--keep-work` is supplied. Use `--dry-run` to print the
plan without processing, and `--overwrite` to replace an existing output.

## CLI

```text
tempo-upscale probe INPUT --target auto|720p|1080p|4k|8k|HEIGHT --json
tempo-upscale upscale INPUT -o OUTPUT [options]
tempo-upscale selfcheck [--json]
```

Important `upscale` options:

| Option | Default | Meaning |
| --- | --- | --- |
| `--target` | `auto` | One +360 rung by default; presets or numeric height |
| `--quality` | `balanced` | `fast`, `balanced`, or `max` |
| `--tier` | `auto` | `1` Python/OpenCV, `2` pure FFmpeg, or automatic |
| `--chunk` | `10` | Seconds per keyframe chunk; `0` disables chunking |
| `--resume` | off | Skip chunks with valid `.done` markers |
| `--codec` | `libx265` | Output video encoder; must support 10-bit |
| `--crf` | `18` | x265-style constant rate factor |
| `--no-subtitles` | off | Do not copy subtitle streams |
| `--dry-run` | off | Preflight only; no work files or output |

`probe --json` includes `requested_rungs`, a conservative
`recommended_rungs`/`recommended_target`, `est_seconds`,
`worst_case_seconds`, `est_disk_gb`, `est_work_disk_gb`, the full rung list,
and warnings. The runtime and bitrate numbers are planning heuristics.

## The +360 ladder

For a 640×360 source, height advances by 360 and width preserves 16:9, rounded
to even dimensions for 4:2:0:

| Rung | Resolution | Step |
| ---: | --- | ---: |
| input | 640×360 | 1.00× |
| +1 | 1280×720 | 2.00× |
| +2 | 1920×1080 | 1.50× |
| +3 | 2560×1440 | 1.33× |
| +4 | 3200×1800 | 1.25× |
| +5 | 3840×2160 | 1.20× |
| +6 | 4480×2520 | 1.17× |
| +7 | 5120×2880 | 1.14× |
| +8 | 5760×3240 | 1.13× |
| +9 | 6400×3600 | 1.11× |
| +10 | 7040×3960 | 1.10× |
| +11 | 7680×4320 | 1.09× |

Temporal Drizzle runs once at the first rung. Later rungs are single-frame
edge-guided upscale + CAS + source-anchored IBP. Non-standard numeric targets
are supported; the final rung is the exact requested height.

## Architecture

```text
FFmpeg decoder -> indexed 3–5 frame sliding window -> TEMPO-IBP ladder (Y)
                                                              |
                                      Lanczos U/V + 10-bit dither/pack
                                                              |
                                              FFmpeg 10-bit encoder
                                                              |
                                      concat chunks -> copy original audio/metadata
```

Tier 1 decodes to limited-range 10-bit 4:2:0 through FFmpeg so source range
conversion is handled by FFmpeg and the output is tagged consistently. Core
math uses normalized float32 luma. Display rotation is applied before scaling;
variable-frame-rate inputs are emitted as constant-frame-rate video at the
probed average rate. Tier 2 builds a
CPU filtergraph from `deblock`, `hqdn3d`, stepped `spline` scales, `cas`,
`unsharp`, and subtle `noise` dithering when those filters are advertised by
the local FFmpeg build. Unavailable filters are skipped.

## Tests and CI

Tests use synthetic NumPy frames and fake streaming pipes; they do not need a
media download or FFmpeg:

```bash
python -m pip install -e '.[test]'
pytest -q
```

The tests cover ladder geometry, IBP reprojection error, DIS flow direction,
streaming frame counts, raw 10-bit packing, sharpening/dither, probe reports,
resume markers, and fallback graph construction. GitHub Actions runs the unit
tests and a pure-FFmpeg smoke test on the bundled demo clip.

## Agent use

Read [`AGENTS.md`](AGENTS.md) for the safe workflow and [`SKILL.md`](SKILL.md)
for invocation rules and limits. [`examples/agent_prompt.md`](examples/agent_prompt.md)
contains a ready-to-paste prompt, and [`examples/demo_expected.md`](examples/demo_expected.md)
shows demo commands.

## License

MIT; see [`LICENSE`](LICENSE).
