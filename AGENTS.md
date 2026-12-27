# AGENTS.md — instructions for coding agents

You are helping run **TEMPO-UPSCALE**, a deterministic CPU video upscaler. The
tool is intended to be safe to invoke from Claude Code, Codex, Cursor, or another
agent. Do not replace it with a generative/AI upscaler.

## Non-negotiable rules

1. **Preflight first.** Run `tempo-upscale probe INPUT --target TARGET --json`
   before a real encode. Read `requested_rungs`, `recommended_rungs`,
   `est_seconds`, `worst_case_seconds`, `est_disk_gb`, and `warnings`.
2. **Start conservative.** `auto` means one +360 rung. For a first run, prefer
   `auto`, `720p`, or `1080p`. Do not choose `8k`, high frame rates, or a long
   video merely because the command is available; get explicit user approval
   after showing the probe estimates.
3. **Use streaming/chunk resume for long jobs.** Use `--chunk 10 --resume` for
   long videos. Never load a whole video into Python memory. Keep the work
   directory after a failure so completed chunks can be skipped.
4. **Protect files.** Input and output must differ. Do not pass `--overwrite`
   unless the user explicitly requested replacement. Do not delete a work
   directory containing `.done` markers.
5. **Be honest about tiers and limits.** Tier 1 uses OpenCV DIS + IBP. Tier 2 is
   a pure-FFmpeg approximation without temporal sub-pixel recovery. No static
   shot can reveal detail that is absent from its pixels; never promise that it
   can.
6. **Verify the result.** After encoding, check that the output exists and run
   `ffprobe` on it when available. Report the actual target, tier, chunk count,
   and any warnings rather than claiming a quality result you did not inspect.

## Standard workflow

```bash
# 1. Environment and preflight
 tempo-upscale selfcheck
 tempo-upscale probe input.mp4 --target auto --json

# 2. Optional no-write plan check
 tempo-upscale upscale input.mp4 -o output.mkv --target auto --dry-run --json

# 3. Conservative encode
 tempo-upscale upscale input.mp4 -o output.mkv --target auto --chunk 10

# 4. Resume the same job after an interruption
 tempo-upscale upscale input.mp4 -o output.mkv --target auto --chunk 10 --resume
```

For a short demo, `--chunk 0` avoids unnecessary segment muxing:

```bash
tempo-upscale upscale examples/demo_input.mp4 -o demo_720p.mkv \
  --target 720p --chunk 0 --no-subtitles
```

## Safety limits

- Hard target ceiling: 8K / 4320 pixels high.
- Conservative probe recommendation: at most two rungs; the requested ladder is
  still reported so the user can make an informed choice.
- Default chunking: 10 seconds; `--chunk 0` disables it.
- 4:2:0 processing requires even source dimensions.
- FFmpeg, ffprobe, and a 10-bit-capable encoder (normally `libx265`) are required
  for real encoding. Python NumPy/OpenCV are required only for Tier 1.
- Runtime/disk values from `probe` are heuristics, not guarantees.

If a required executable or dependency is missing, stop and tell the user what
to install or which environment variable (`FFMPEG_BINARY`, `FFPROBE_BINARY`, or
`PYTHON`) to set. Do not silently switch to a GPU or an AI service.
