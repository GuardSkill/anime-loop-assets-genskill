from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
from pathlib import Path

import numpy as np

from bootstrap_assets import ensure_rembg_model
from env_utils import SKILL_ROOT, load_skill_env, require_env, set_rembg_cache
from media import (
    apply_speed_factor,
    compute_motion_score,
    evaluate_cutout_frames,
    find_best_loop_window,
    fit_to_canvas,
    normalize_speed_factor,
    parse_background_color,
    prepare_reference_image,
    read_video_frames,
    recommend_speed_factor,
    remove_background,
    resample_frames,
    save_frames,
    write_mp4,
    write_sprite_sheet,
    write_webp,
)
from providers import DoubaoSeedanceClient, GeminiClient, KlingClient, VideoCandidate


def is_env_enabled(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).strip().lower() == "true"


def resolve_rembg_models() -> list[str]:
    raw = os.getenv("RMBG_CANDIDATE_MODELS", "").strip()
    source = raw or os.getenv("RMBG_MODEL", "isnet-anime")
    models: list[str] = []
    for item in source.split(","):
        normalized = item.strip()
        if normalized and normalized not in models:
            models.append(normalized)
    return models or ["isnet-anime"]


def resolve_rembg_fallback_score_threshold() -> float:
    return max(0.0, min(100.0, float(os.getenv("RMBG_FALLBACK_SCORE_THRESHOLD", "80"))))


def build_prompts(motion: str, character_name: str | None) -> dict:
    subject = (
        f"the anime/cartoon character named {character_name} from the uploaded reference image"
        if character_name
        else "the same anime/cartoon character from the uploaded reference image"
    )
    image_prompt = (
        f"Generate a clean animation keyframe of {subject}. "
        f"Full body, centered composition, preserve face, hair, costume, palette and silhouette. "
        "Keep the whole character clearly inside the frame with a modest but reliable white margin on each side. "
        "Leave enough headroom, foot room, and side padding so ears, paws, tail, and the expected jump arc stay safely inside the frame. "
        "Do not crop body parts, and pull the camera back a little when needed so the action still reads cleanly without touching the frame edges. "
        f"The character is preparing to perform this action: {motion}. "
        f"White background, single subject, no extra props, no scenery, no text."
    )
    video_prompt = (
        f"{subject} performs this action: {motion}. "
        "Fixed camera, in-place motion, full body visible in every frame, no scene cut, no zoom, no pan, "
        "no camera shake, clean white background, clear anticipation and follow-through, "
        "keep a modest but clearly visible white safety margin around the character, "
        "and keep ears, paws, tail, and the main jump arc fully inside the frame for the whole shot, "
        "never letting the character touch or cross the frame edges, "
        "using slightly wider framing when needed so the action stays readable, energetic, and safely on screen, "
        "single complete action cycle that is suitable for a looping sprite animation."
    )
    judge_prompt = (
        "Evaluate whether this video is good for extracting a clean looped sprite animation from one anime character. "
        "Return JSON only with keys: overall_score, loop_score, clarity_score, too_slow, too_fast, recommended_speed, reasoning. "
        "overall_score, loop_score and clarity_score are 0-100 numbers. "
        "too_slow and too_fast are boolean. recommended_speed must be one of 0.85, 0.9, 1.0, 1.1, 1.15. "
        "Keep retiming subtle and avoid aggressive speed changes."
    )
    return {
        "image_prompt": image_prompt,
        "video_prompt": video_prompt,
        "judge_prompt": judge_prompt,
    }


def evaluate_framing_score(frames: list) -> dict:
    if not frames:
        return {
            "framing_score": 0.0,
            "border_touch_ratio": 1.0,
            "min_margin_ratio": 0.0,
        }

    margin_scores = []
    touch_ratios = []
    min_margin_ratios = []
    target_margin_ratio = max(0.01, float(os.getenv("FRAMING_TARGET_MARGIN_RATIO", "0.055")))
    border_band_ratio = max(0.005, float(os.getenv("FRAMING_BORDER_BAND_RATIO", "0.02")))
    touch_tolerance = max(0.005, float(os.getenv("FRAMING_TOUCH_TOLERANCE", "0.045")))

    for frame in frames:
        rgb = np.asarray(frame.convert("RGB"), dtype=np.int16)
        white_distance = np.linalg.norm(255 - rgb, axis=2)
        foreground = white_distance > 18.0
        if not foreground.any():
            margin_scores.append(0.0)
            touch_ratios.append(1.0)
            min_margin_ratios.append(0.0)
            continue

        ys, xs = np.where(foreground)
        height, width = foreground.shape
        left = float(xs.min())
        right = float(width - 1 - xs.max())
        top = float(ys.min())
        bottom = float(height - 1 - ys.max())
        min_margin = min(left, right, top, bottom)
        target_margin = max(6.0, min(width, height) * target_margin_ratio)
        min_margin_ratio = min_margin / target_margin
        min_margin_ratios.append(float(max(0.0, min_margin_ratio)))

        border_band = max(3, int(round(min(width, height) * border_band_ratio)))
        border_mask = np.zeros_like(foreground, dtype=bool)
        border_mask[:border_band, :] = True
        border_mask[-border_band:, :] = True
        border_mask[:, :border_band] = True
        border_mask[:, -border_band:] = True
        touch_ratio = float(np.logical_and(foreground, border_mask).sum() / max(foreground.sum(), 1))
        touch_ratios.append(touch_ratio)

        margin_score = 1.0 - min(max(target_margin - min_margin, 0.0) / target_margin, 1.0)
        touch_score = 1.0 - min(touch_ratio / touch_tolerance, 1.0)
        margin_scores.append(margin_score * 0.7 + touch_score * 0.3)

    framing_score = 100.0 * float(np.mean(margin_scores))
    return {
        "framing_score": framing_score,
        "border_touch_ratio": float(np.mean(touch_ratios)),
        "min_margin_ratio": float(np.mean(min_margin_ratios)),
    }


def generate_candidates(
    first_frame_path: Path,
    video_prompt: str,
    work_dir: Path,
) -> tuple[list[VideoCandidate], list[dict]]:
    enable_doubao = is_env_enabled("ENABLE_DOUBAO", "false")
    enable_kling = is_env_enabled("ENABLE_KLING", "true")

    kling_client = KlingClient(
        access_key=require_env("KLING_ACCESS_KEY"),
        secret_key=require_env("KLING_SECRET_KEY"),
        base_url=os.getenv("KLING_BASE_URL", "https://api-beijing.klingai.com"),
    )
    doubao_client = DoubaoSeedanceClient(
        api_key=require_env("DOUBAO_API_KEY"),
        base_url=os.getenv("DOUBAO_API_BASE", "https://ark.cn-beijing.volces.com/api/v3"),
        default_model=os.getenv("DOUBAO_VIDEO_MODEL", "doubao-seedance-1-0-lite-i2v-250428"),
    )

    tasks = []
    if enable_kling:
        tasks.extend(
            [
                ("kling", "baseline", video_prompt),
                ("kling", "snappier", f"{video_prompt} Slightly snappier timing with a decisive readable motion arc."),
            ]
        )
    if enable_doubao:
        tasks.extend(
            [
                ("doubao", "baseline", video_prompt),
                ("doubao", "snappier", f"{video_prompt} Slightly snappier timing with a decisive readable motion arc."),
            ]
        )
    if not tasks:
        raise RuntimeError("No video providers enabled. Set ENABLE_KLING or ENABLE_DOUBAO to true.")
    results: list[VideoCandidate] = []
    failures: list[dict] = []

    def _run(provider_name: str, variation: str, prompt: str) -> VideoCandidate:
        output_path = work_dir / "candidates" / f"{provider_name}_{variation}.mp4"
        if provider_name == "doubao":
            video_path = doubao_client.generate_video(
                image_path=first_frame_path,
                prompt=prompt,
                output_path=output_path,
                polling_interval=3,
                max_retries=120,
            )
            return VideoCandidate(
                provider="doubao",
                model=os.getenv("DOUBAO_VIDEO_MODEL", "doubao-seedance-1-0-lite-i2v-250428"),
                variation=variation,
                prompt=prompt,
                video_path=video_path,
                metadata={"bytes": video_path.stat().st_size},
            )
        video_path = kling_client.generate_video(
            image_path=first_frame_path,
            prompt=prompt,
            output_path=output_path,
            polling_interval=3,
            max_retries=120,
        )
        return VideoCandidate(
            provider="kling",
            model="kling-v3",
            variation=variation,
            prompt=prompt,
            video_path=video_path,
            metadata={"bytes": video_path.stat().st_size},
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, len(tasks))) as executor:
        future_map = {
            executor.submit(_run, provider_name, variation, prompt): (provider_name, variation)
            for provider_name, variation, prompt in tasks
        }
        for future in concurrent.futures.as_completed(future_map):
            provider_name, variation = future_map[future]
            try:
                results.append(future.result())
            except Exception as exc:
                print(f"[warn] {provider_name}/{variation} failed: {exc}")
                failures.append(
                    {
                        "provider": provider_name,
                        "variation": variation,
                        "error_type": type(exc).__name__,
                        "message": str(exc),
                    }
                )

    if not results:
        raise RuntimeError("All candidate video generations failed.")
    return results, failures


def evaluate_candidates(
    candidates: list[VideoCandidate],
    judge_prompt: str,
    gemini_client: GeminiClient,
) -> list[dict]:
    evaluations = []
    use_gemini_judge = is_env_enabled("ENABLE_GEMINI_JUDGE", "false")
    for candidate in candidates:
        frames, fps = read_video_frames(candidate.video_path)
        motion_score = compute_motion_score(frames)
        heuristic_speed = recommend_speed_factor(frames)
        heuristic_component = 100.0 * max(0.0, min(1.0, motion_score))
        framing = evaluate_framing_score(frames)
        if use_gemini_judge:
            try:
                judge = gemini_client.judge_video(candidate.video_path, judge_prompt, timeout_seconds=45)
            except Exception as exc:
                judge = {
                    "overall_score": 50,
                    "too_slow": heuristic_speed > 1.0,
                    "too_fast": heuristic_speed < 1.0,
                    "recommended_speed": heuristic_speed,
                    "reasoning": str(exc),
                }
        else:
            judge = {
                "overall_score": 50 + heuristic_component * 0.5,
                "too_slow": heuristic_speed > 1.0,
                "too_fast": heuristic_speed < 1.0,
                "recommended_speed": heuristic_speed,
                "reasoning": "Gemini judge disabled; used heuristic ranking.",
            }
        recommended_speed = normalize_speed_factor(float(judge.get("recommended_speed", heuristic_speed)))
        overall_score = float(judge.get("overall_score", 50))
        combined_score = overall_score * 0.55 + heuristic_component * 0.15 + framing["framing_score"] * 0.30
        evaluations.append(
            {
                "candidate": candidate,
                "frames": frames,
                "fps": fps,
                "motion_score": motion_score,
                "framing": framing,
                "heuristic_speed": heuristic_speed,
                "judge": judge,
                "recommended_speed": recommended_speed,
                "combined_score": combined_score,
            }
        )
    evaluations.sort(key=lambda item: item["combined_score"], reverse=True)
    return evaluations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create a loopable sprite animation from one anime reference image.")
    parser.add_argument("--image", required=True, help="Path to the source character image.")
    parser.add_argument("--motion", required=True, help="Requested motion, for example: waving in place.")
    parser.add_argument("--output-dir", required=True, help="Output directory for the final assets.")
    parser.add_argument("--character-name", default="", help="Optional character name for prompt grounding.")
    parser.add_argument("--frame-size", type=int, default=512, help="Final square frame size.")
    parser.add_argument("--loop-frames", type=int, default=24, help="Final frame count.")
    parser.add_argument("--fps", type=int, default=24, help="Final webp/mp4 fps.")
    parser.add_argument("--preview-bg", default="black", help="Preview background for mp4: black, white, gray, or #RRGGBB.")
    parser.add_argument("--keep-workdir", action="store_true", help="Keep intermediate artifacts.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    load_skill_env()
    set_rembg_cache()
    rembg_models = resolve_rembg_models()
    rembg_fallback_threshold = resolve_rembg_fallback_score_threshold()
    for model_name in rembg_models:
        ensure_rembg_model(model_name)

    source_image = Path(args.image).resolve()
    if not source_image.exists():
        raise FileNotFoundError(source_image)

    output_dir = Path(args.output_dir).resolve()
    preview_bg = parse_background_color(args.preview_bg)
    work_dir = output_dir / "work"
    first_frame_dir = work_dir / "first_frame"
    work_dir.mkdir(parents=True, exist_ok=True)
    first_frame_dir.mkdir(parents=True, exist_ok=True)
    prepared_reference_path = first_frame_dir / "reference_padded.png"

    prompts = build_prompts(args.motion, args.character_name or None)
    gemini_client = GeminiClient(
        api_key=require_env("GEMINI_API_KEY"),
        image_model=os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image-preview"),
        judge_model=os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.1-pro-preview"),
    )

    first_frame_path = first_frame_dir / "first_frame.png"
    print("[stage] prepare_reference")
    prepare_reference_image(source_image, prepared_reference_path)
    print("[stage] generate_first_frame")
    first_frame_status = "generated"
    try:
        gemini_client.generate_first_frame(prepared_reference_path, prompts["image_prompt"], first_frame_path)
    except Exception as exc:
        print(f"[warn] Gemini first-frame generation failed, fallback to source image: {exc}")
        shutil.copy2(prepared_reference_path, first_frame_path)
        first_frame_status = "source_fallback"

    print("[stage] generate_candidates")
    candidates, candidate_failures = generate_candidates(first_frame_path, prompts["video_prompt"], work_dir)
    print(f"[stage] generated_candidates={len(candidates)}")
    print("[stage] evaluate_candidates")
    evaluations = evaluate_candidates(candidates, prompts["judge_prompt"], gemini_client)
    best = evaluations[0]

    print("[stage] retime_and_find_loop")
    retimed_frames = apply_speed_factor(best["frames"], best["recommended_speed"])
    start, end, loop_score = find_best_loop_window(retimed_frames)
    cycle_frames = retimed_frames[start:end]
    sampled_frames = [fit_to_canvas(frame, args.frame_size) for frame in resample_frames(cycle_frames, args.loop_frames)]
    print("[stage] remove_background")
    rembg_selection_mode = "threshold_fallback" if len(rembg_models) > 1 else "single_model"
    allow_white_key = len(rembg_models) == 1
    background_candidates_dir = work_dir / "background_candidates"
    rembg_evaluations: list[dict] = []
    best_cutout: dict | None = None
    rembg_models_run: list[str] = []
    for index, model_name in enumerate(rembg_models):
        print(f"[stage] remove_background model={model_name}")
        model_frames = remove_background(
            sampled_frames,
            model_name=model_name,
            allow_white_key=allow_white_key,
        )
        quality = evaluate_cutout_frames(model_frames)
        evaluation = {
            "model_name": model_name,
            "score": quality["total_score"],
            "metrics": quality,
        }
        if args.keep_workdir:
            preview_dir = background_candidates_dir / model_name
            preview_frames_dir = preview_dir / "frames"
            preview_loop_path = preview_dir / "loop.mp4"
            save_frames(model_frames, preview_frames_dir)
            write_mp4(model_frames, preview_loop_path, fps=args.fps, background=preview_bg)
            evaluation["preview_loop_video"] = str(preview_loop_path)
            evaluation["preview_frames_dir"] = str(preview_frames_dir)
        rembg_evaluations.append(evaluation)
        rembg_models_run.append(model_name)
        if best_cutout is None or evaluation["score"] > best_cutout["score"]:
            best_cutout = {
                "model_name": model_name,
                "score": evaluation["score"],
                "metrics": quality,
                "frames": model_frames,
            }
        if index == 0 and len(rembg_models) > 1 and evaluation["score"] >= rembg_fallback_threshold:
            print(
                f"[stage] remove_background fallback_skipped primary_score={evaluation['score']:.2f} "
                f"threshold={rembg_fallback_threshold:.2f}"
            )
            break

    if best_cutout is None:
        raise RuntimeError("Background removal did not produce any candidates.")
    final_frames = best_cutout["frames"]

    frames_dir = output_dir / "frames"
    loop_video_path = output_dir / "loop.mp4"
    webp_path = output_dir / "loop_transparent.webp"
    sprite_sheet_path = output_dir / "sprite_sheet.png"
    metadata_path = output_dir / "metadata.json"

    print("[stage] export_outputs")
    save_frames(final_frames, frames_dir)
    write_mp4(final_frames, loop_video_path, fps=args.fps, background=preview_bg)
    write_webp(final_frames, webp_path, fps=args.fps)
    write_sprite_sheet(final_frames, sprite_sheet_path)

    metadata = {
        "skill_root": str(SKILL_ROOT),
        "source_image": str(source_image),
        "prepared_reference_image": str(prepared_reference_path),
        "first_frame": str(first_frame_path),
        "first_frame_status": first_frame_status,
        "providers_enabled": {
            "kling": is_env_enabled("ENABLE_KLING", "true"),
            "doubao": is_env_enabled("ENABLE_DOUBAO", "false"),
        },
        "judge_mode": "gemini" if is_env_enabled("ENABLE_GEMINI_JUDGE", "false") else "heuristic",
        "rembg_model": best_cutout["model_name"],
        "rembg_candidate_models": rembg_models,
        "rembg_models_run": rembg_models_run,
        "rembg_selection_mode": rembg_selection_mode,
        "rembg_fallback_score_threshold": rembg_fallback_threshold,
        "rembg_white_key_allowed": allow_white_key,
        "rembg_evaluations": rembg_evaluations,
        "rembg_selected_score": best_cutout["score"],
        "rembg_selected_metrics": best_cutout["metrics"],
        "selected_provider": best["candidate"].provider,
        "selected_model": best["candidate"].model,
        "variation": best["candidate"].variation,
        "recommended_speed": best["recommended_speed"],
        "preview_background": args.preview_bg,
        "loop_window": {"start": start, "end": end, "score": loop_score},
        "candidate_failures": candidate_failures,
        "candidates": [
            {
                "provider": item["candidate"].provider,
                "model": item["candidate"].model,
                "variation": item["candidate"].variation,
                "video_path": str(item["candidate"].video_path),
                "video_bytes": item["candidate"].metadata.get("bytes"),
                "combined_score": item["combined_score"],
                "motion_score": item["motion_score"],
                "framing": item["framing"],
                "heuristic_speed": item["heuristic_speed"],
                "judge": item["judge"],
            }
            for item in evaluations
        ],
        "outputs": {
            "frames_dir": str(frames_dir),
            "loop_video": str(loop_video_path),
            "transparent_webp": str(webp_path),
            "sprite_sheet": str(sprite_sheet_path),
        },
        "frame_count": len(final_frames),
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    if not args.keep_workdir and work_dir.exists():
        shutil.rmtree(work_dir)

    print(json.dumps(metadata["outputs"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
