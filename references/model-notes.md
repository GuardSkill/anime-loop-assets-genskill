# Model Notes

- Use Gemini image generation for the prepared first frame. The default image model is `gemini-3.1-flash-image-preview`.
- Use Kling and Doubao only when their corresponding environment flags are enabled.
- Keep the image prompt anchored to `white background`.
- Keep the video prompt anchored to `fixed camera`, `in-place motion`, and `single complete action cycle`.
- As of 2026-04-08, this skill maps Doubao video generation to the `doubao-seedance-*` family. `Seedream` is an image family, while `Seedance` is the video family used in this workflow.
- As of 2026-04-08, the default Doubao video model in this skill is `doubao-seedance-2-0-260128`.
- The Doubao wrapper appends `--resolution`, `--ratio`, `--dur`, `--camerafixed`, and `--watermark` to the text prompt rather than sending `duration` as a top-level field.
- Use Gemini video judging only as an optional ranking layer. Keep loop extraction deterministic so reruns stay stable and cheap.
