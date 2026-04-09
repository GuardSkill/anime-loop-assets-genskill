# Anime Loop Assets GenSkill

Turn one anime or cartoon character image into loopable animation assets:

- transparent PNG frames
- transparent animated WebP
- sprite sheet
- preview MP4
- metadata about the selected provider and loop window

This repository packages the workflow as a Codex skill. It uses Gemini to prepare a stronger first frame, generates candidate motion clips with Kling and/or Doubao, removes the background with `rembg/isnet-anime`, extracts a stable loop, and exports game-friendly assets.

## What This Skill Is For

Use this skill when you want to:

- convert a single character image into a looping idle, walk, jump, dance, or wave animation
- generate transparent animation assets for 2D games
- export a preview video plus sprite-ready deliverables from one reference image

## Repository Layout

- `SKILL.md`: skill instructions for Codex
- `agents/openai.yaml`: UI metadata for the skill
- `scripts/pipeline.py`: main entry point for generation
- `scripts/providers.py`: Gemini, Kling, and Doubao wrappers
- `scripts/media.py`: loop extraction, background removal, and export helpers
- `scripts/bootstrap_assets.py`: optional cache warm-up for the rembg model
- `references/model-notes.md`: provider and prompt notes

## Requirements

- Python 3.11+
- `ffmpeg` available on `PATH`
- API keys for the providers you want to enable

Install dependencies:

```bash
pip install -r requirements.txt
```

## Environment Setup

Copy `.env.example` to `.env` inside this repository and fill in the keys you need.

Important:

- keep secrets in this repository's local `.env`
- do not commit `.env`
- the rembg model cache is downloaded at runtime and should not be committed

Example:

```bash
copy .env.example .env
```

## Usage

Optionally warm the rembg cache before the first generation:

```bash
python scripts/bootstrap_assets.py
```

Run the full pipeline:

```bash
python scripts/pipeline.py ^
  --image .\input\character.png ^
  --motion "wave in place, suitable for a looping sprite action" ^
  --preview-bg black ^
  --output-dir .\outputs\wave
```

## Outputs

The pipeline exports:

- `frames/`: transparent PNG frame sequence
- `sprite_sheet.png`: transparent sprite sheet
- `loop_transparent.webp`: transparent animated preview
- `loop.mp4`: non-alpha preview video
- `metadata.json`: provider, scoring, timing, and loop metadata

## Notes

- The default workflow prefers a white background for the generated first frame.
- Video prompts are anchored to fixed camera, in-place motion, and a single readable action cycle.
- If Gemini judging is disabled or fails, the pipeline falls back to heuristic ranking.
- Doubao video generation in this skill targets the `Seedance` family, not `Seedream`.

## License

MIT. See [LICENSE](./LICENSE).
