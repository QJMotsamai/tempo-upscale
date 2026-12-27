---
name: tempo-upscale
description: Safe CPU-only TEMPO-IBP video upscaling with preflight, streaming chunks, resume, and a pure-FFmpeg fallback.
---

# TEMPO-UPSCALE invocation skill

## When to use

Use this skill when a user wants to enlarge or clean a video on CPU without a
GPU, model weights, or generated/fake detail.

## Required invocation sequence

1. `tempo-upscale selfcheck`
2. `tempo-upscale probe INPUT --target TARGET --json`
3. Read the JSON estimates and warnings; choose a conservative target with the
   user when the request is expensive.
4. Optionally run `tempo-upscale upscale INPUT -o OUTPUT --target TARGET
   --dry-run --json`.
5. Encode with `tempo-upscale upscale INPUT -o OUTPUT --target TARGET --chunk 10`.
6. If interrupted, repeat the identical command with `--resume`.
7. Verify the output exists and inspect it with `ffprobe` when possible.

## Safety limits

| Limit | Rule |
| --- | --- |
| Target | Maximum 8K / 4320 pixels high; default `auto` is one +360 rung |
| Recommendation | Probe recommends at most two rungs for conservative CPU use |
| Chunking | Default 10 seconds; use `--chunk 0` only for short/single-pass jobs |
| Resume | Preserve the work directory and `.done` markers after failure |
| Overwrite | Require explicit user approval and `--overwrite` |
| Dimensions | Source width and height must be even for 4:2:0 |
| Dependencies | FFmpeg + ffprobe + 10-bit encoder; Tier 1 also needs NumPy/OpenCV DIS |
| Quality claims | No missing detail can be invented; Tier 2 is an approximation |

## Command templates

```bash
# JSON preflight
tempo-upscale probe input.mp4 --target 1080p --json

# Conservative streaming encode
tempo-upscale upscale input.mp4 -o output.mkv --target 1080p --chunk 10

# Resume after timeout/interruption
tempo-upscale upscale input.mp4 -o output.mkv --target 1080p --chunk 10 --resume

# Pure-FFmpeg compatibility path (no Python imaging dependencies)
tempo-upscale upscale input.mp4 -o output.mkv --target 720p --chunk 0 --tier 2
```

## Failure behavior

Stop and report missing ffmpeg/ffprobe, odd dimensions, unsupported targets, or
insufficient disk/time budget. Do not silently delete work files, overwrite the
input, or substitute a generative upscaler.
