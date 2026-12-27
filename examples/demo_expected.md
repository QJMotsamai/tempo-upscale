# Demo commands

The bundled `demo_input.mp4` is a tiny, fully synthetic 640×360 clip with hard
edges, text, and a moving sub-pixel rectangle. It is intended for smoke tests,
not as a quality benchmark.

```bash
# Check dependencies and inspect the preflight plan.
tempo-upscale selfcheck
tempo-upscale probe examples/demo_input.mp4 --target 720p --json

# Full Tier 1 path (requires NumPy + OpenCV + FFmpeg).
tempo-upscale upscale examples/demo_input.mp4 -o demo_720p.mkv \
  --target 720p --chunk 0 --tier 1 --no-subtitles

# Pure-FFmpeg compatibility path.
tempo-upscale upscale examples/demo_input.mp4 -o demo_720p_ffmpeg.mkv \
  --target 720p --chunk 0 --tier 2 --no-subtitles

# Inspect the resulting streams and dimensions.
ffprobe -v error -show_entries stream=codec_name,width,height,pix_fmt \
  -of json demo_720p.mkv
```

Compare the output visually for clean edges and absence of blocky upscaling.
Do not expect the demo to prove recovery of detail that is absent from a static
source frame. Tier 2 is a compatibility fallback and will not perform the
Tier 1 optical-flow/IBP reconstruction.
