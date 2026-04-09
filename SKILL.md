---
name: anime-loop-assets-genskill
description: Generate loopable animation assets, transparent frames, sprite sheets, or short preview videos from a single anime/cartoon character image. Use when Codex needs to turn one uploaded character image into a looping action asset pack for games, previews, or transparent exports.
---

# Anime Loop Assets GenSkill

Use this skill to turn one anime or cartoon character image into a loop-ready action asset pack.

## Trigger Examples

- `generate a looping action from this character image`
- `turn this character into transparent game frames`
- `make a short loop animation from this character art`
- `export a sprite sheet and transparent WebP for this character`
- `turn this character image into a looping sprite animation`

## Workflow

1. Load `./.env` from the skill directory before running any provider call.
2. Save any user-supplied Gemini, Kling, Doubao, or Tinify keys into this skill folder's `./.env`, not into a repo-root env file.
3. Ensure the `rembg` model exists locally. Let `scripts/bootstrap_assets.py` or `scripts/pipeline.py` download it into `assets/rembg-cache/` on first use.
4. Run `scripts/pipeline.py` with the source image, motion description, and output directory.
5. Return `loop.mp4`, `loop_transparent.webp`, `sprite_sheet.png`, `frames/`, and `metadata.json`.

## Commands

Install dependencies:

```bash
pip install -r requirements.txt
```

Optionally warm the rembg cache:

```bash
python scripts/bootstrap_assets.py
```

Run the full pipeline:

```bash
python scripts/pipeline.py \
  --image ./input/character.png \
  --motion "wave in place, suitable for a looping sprite action" \
  --preview-bg black \
  --output-dir ./outputs/wave
```

## Defaults

- Add `white background` to the first-frame prompt.
- Add `fixed camera`, `in-place motion`, and `single complete action cycle` to the video prompt.
- Generate up to four video candidates total across enabled providers.
- Use Gemini for candidate judging only when `ENABLE_GEMINI_JUDGE=true`.
- Apply only subtle speed correction before loop extraction.
- Export `24` final frames by default.
- Export transparent `webp`, transparent `png` frames, a transparent sprite sheet, and a preview `mp4`.
- Treat the rembg `.onnx` file as runtime cache, not as a repository asset.

## Files

- `scripts/bootstrap_assets.py`: download or warm the rembg model cache
- `scripts/pipeline.py`: orchestrate the full image-to-loop pipeline
- `scripts/providers.py`: provider wrappers for Gemini, Kling, and Doubao
- `scripts/media.py`: frame extraction, background removal, loop detection, and export helpers
- `references/model-notes.md`: prompt and provider notes

## Operating Rules

- Prefer the bundled scripts over rewriting provider calls inline.
- Keep secrets in `./.env`.
- Do not commit `.env`, cached `.onnx` models, generated outputs, or `__pycache__`.
- Do not treat `assets/rembg-cache/*.onnx` as a checked-in asset.
- Keep Doubao video generation on the `Seedance` family unless the API contract changes.
- If Gemini judging fails, continue with heuristic ranking instead of stopping the workflow.
