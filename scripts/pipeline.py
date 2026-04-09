from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
from pathlib import Path

from bootstrap_assets import ensure_rembg_model
from env_utils import SKILL_ROOT, load_skill_env, require_env, set_rembg_cache
from media import (
    apply_speed_factor,
    parse_background_color,
    compute_motion_score,
    find_best_loop_window,
    fit_to_canvas,
    normalize_speed_factor,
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


def build_prompts(motion: str, character_name: str | None) -> dict:
    subject = (
        f"the anime/cartoon character named {character_name} from the uploaded reference image"
        if character_name
        else "the same anime/cartoon character from the uploaded reference image"
    )
    image_prompt = (
        f"Generate a clean animation keyframe of {subject}. "
        f"Full body, centered composition, preserve face, hair, costume, palette and silhouette. "
        f"The character is preparing to perform this action: {motion}. "
        f"White background, single subject, no extra props, no scenery, no text."
    )
    video_prompt = (
        f"{subject} performs this action: {motion}. "
        "Fixed camera, in-place motion, full body visible, no scene cut, no zoom, no pan, "
        "no camera shake, clean white background, clear anticipation and follow-through, "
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
        combined_score = overall_score * 0.8 + heuristic_component * 0.2
        evaluations.append(
            {
                "candidate": candidate,
                "frames": frames,
                "fps": fps,
                "motion_score": motion_score,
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
    ensure_rembg_model(os.getenv("RMBG_MODEL", "isnet-anime"))

    source_image = Path(args.image).resolve()
    if not source_image.exists():
        raise FileNotFoundError(source_image)

    output_dir = Path(args.output_dir).resolve()
    preview_bg = parse_background_color(args.preview_bg)
    work_dir = output_dir / "work"
    first_frame_dir = work_dir / "first_frame"
    work_dir.mkdir(parents=True, exist_ok=True)
    first_frame_dir.mkdir(parents=True, exist_ok=True)

    prompts = build_prompts(args.motion, args.character_name or None)
    gemini_client = GeminiClient(
        api_key=require_env("GEMINI_API_KEY"),
        image_model=os.getenv("GEMINI_IMAGE_MODEL", "gemini-3.1-flash-image-preview"),
        judge_model=os.getenv("GEMINI_JUDGE_MODEL", "gemini-3.1-pro-preview"),
    )

    first_frame_path = first_frame_dir / "first_frame.png"
    print("[stage] generate_first_frame")
    first_frame_status = "generated"
    try:
        gemini_client.generate_first_frame(source_image, prompts["image_prompt"], first_frame_path)
    except Exception as exc:
        print(f"[warn] Gemini first-frame generation failed, fallback to source image: {exc}")
        shutil.copy2(source_image, first_frame_path)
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
    final_frames = remove_background(
        sampled_frames,
        model_name=os.getenv("RMBG_MODEL", "isnet-anime"),
    )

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
        "first_frame": str(first_frame_path),
        "first_frame_status": first_frame_status,
        "providers_enabled": {
            "kling": is_env_enabled("ENABLE_KLING", "true"),
            "doubao": is_env_enabled("ENABLE_DOUBAO", "false"),
        },
        "judge_mode": "gemini" if is_env_enabled("ENABLE_GEMINI_JUDGE", "false") else "heuristic",
        "rembg_model": os.getenv("RMBG_MODEL", "isnet-anime"),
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
