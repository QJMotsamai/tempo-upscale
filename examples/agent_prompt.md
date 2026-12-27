# Copy-paste agent prompt

You are operating in the `tempo-upscale` repository. Use only the local CPU
pipeline; do not use a GPU, generative model, or AI upscaler.

1. Run `tempo-upscale selfcheck` and then
   `tempo-upscale probe INPUT --target auto --json`.
2. Show me the requested and recommended rungs, estimated runtime, estimated
   disk use, and warnings before starting a real encode.
3. Unless I explicitly approve a more expensive target, use `auto` or `720p`.
   For long videos use `--chunk 10 --resume`; never load the whole video into
   memory and never delete resume markers.
4. Run a `--dry-run` first if the target is above 1080p or the video is long.
5. After encoding, verify that the output exists and report the actual target,
   tier, chunk count, and any limitations. Do not claim that missing static
   detail can be recovered.

Replace `INPUT` with the user's file and keep the input and output paths
different. Ask before using `--overwrite`.
