from __future__ import annotations

import io
import math
import os
import subprocess
import tempfile
from pathlib import Path

import cv2
import imageio.v2 as imageio
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageOps


def parse_background_color(value: str) -> tuple[int, int, int]:
    normalized = (value or "black").strip().lower()
    presets = {
        "black": (0, 0, 0),
        "white": (255, 255, 255),
        "gray": (127, 127, 127),
        "transparent": (0, 0, 0),
    }
    if normalized in presets:
        return presets[normalized]
    if normalized.startswith("#") and len(normalized) == 7:
        return (
            int(normalized[1:3], 16),
            int(normalized[3:5], 16),
            int(normalized[5:7], 16),
        )
    raise ValueError(f"Unsupported preview background: {value}")


def _detect_subject_bbox(image: Image.Image) -> tuple[int, int, int, int]:
    rgba = image.convert("RGBA")
    alpha = np.asarray(rgba.getchannel("A"), dtype=np.uint8)
    if alpha.max() > 0:
        subject_mask = alpha > 8
    else:
        rgb = np.asarray(rgba.convert("RGB"), dtype=np.int16)
        subject_mask = np.linalg.norm(255 - rgb, axis=2) > 18.0
    if not subject_mask.any():
        return 0, 0, rgba.width, rgba.height
    ys, xs = np.where(subject_mask)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def prepare_reference_image(
    reference_image: Path,
    output_path: Path,
    margin_ratio: float | None = None,
) -> Path:
    ratio = margin_ratio if margin_ratio is not None else _env_float("REFERENCE_MARGIN_RATIO", 0.12)
    ratio = max(0.02, min(0.3, float(ratio)))
    source = Image.open(reference_image).convert("RGBA")
    left, top, right, bottom = _detect_subject_bbox(source)
    subject_width = max(1, right - left)
    subject_height = max(1, bottom - top)
    margin_x = max(12, int(round(subject_width * ratio)))
    margin_y = max(12, int(round(subject_height * ratio)))
    target_width = max(source.width, subject_width + margin_x * 2)
    target_height = max(source.height, subject_height + margin_y * 2)

    subject_center_x = (left + right) / 2.0
    subject_center_y = (top + bottom) / 2.0
    paste_x = int(round(target_width / 2.0 - subject_center_x))
    paste_y = int(round(target_height / 2.0 - subject_center_y))

    canvas = Image.new("RGBA", (target_width, target_height), (255, 255, 255, 255))
    canvas.paste(source, (paste_x, paste_y), source)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path)
    return output_path


def compose_on_background(frame: Image.Image, background: tuple[int, int, int]) -> Image.Image:
    rgba = frame.convert("RGBA")
    composed = Image.new("RGB", rgba.size, background)
    composed.paste(rgba, mask=rgba.split()[-1])
    return composed


def read_video_frames(video_path: Path) -> tuple[list[Image.Image], float]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise OSError(f"Unable to open video: {video_path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    frames: list[Image.Image] = []
    while True:
        success, frame = capture.read()
        if not success:
            break
        frame_rgba = cv2.cvtColor(frame, cv2.COLOR_BGR2RGBA)
        frames.append(Image.fromarray(frame_rgba))
    capture.release()
    if not frames:
        raise RuntimeError(f"No frames extracted from video: {video_path}")
    return frames, float(fps)


def _frame_tensor(frame: Image.Image, size: int = 96) -> np.ndarray:
    contained = ImageOps.contain(frame.convert("RGBA"), (size, size), Image.Resampling.LANCZOS)
    padded = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    x = (size - contained.width) // 2
    y = (size - contained.height) // 2
    padded.paste(contained, (x, y), contained)
    return np.asarray(padded).astype(np.float32) / 255.0


def _frame_similarity(frame_a: Image.Image, frame_b: Image.Image) -> float:
    tensor_a = _frame_tensor(frame_a)
    tensor_b = _frame_tensor(frame_b)
    diff = np.abs(tensor_a - tensor_b).mean()
    return float(max(0.0, 1.0 - diff))


def _frame_signature(frame: Image.Image, size: int = 48) -> np.ndarray:
    contained = ImageOps.contain(frame.convert("L"), (size, size), Image.Resampling.BILINEAR)
    canvas = Image.new("L", (size, size), 255)
    x = (size - contained.width) // 2
    y = (size - contained.height) // 2
    canvas.paste(contained, (x, y))
    return np.asarray(canvas).astype(np.float32) / 255.0


def compute_motion_score(frames: list[Image.Image]) -> float:
    if len(frames) < 2:
        return 0.0
    diffs = []
    previous = _frame_tensor(frames[0], size=72)
    for frame in frames[1:]:
        current = _frame_tensor(frame, size=72)
        diffs.append(np.abs(current - previous).mean())
        previous = current
    return float(np.mean(diffs) * 4.0)


def normalize_speed_factor(factor: float) -> float:
    allowed = (0.85, 0.9, 1.0, 1.1, 1.15)
    bounded = min(max(float(factor), allowed[0]), allowed[-1])
    return min(allowed, key=lambda item: abs(item - bounded))


def recommend_speed_factor(frames: list[Image.Image]) -> float:
    motion_score = compute_motion_score(frames)
    if motion_score < 0.05:
        return 1.15
    if motion_score < 0.08:
        return 1.1
    if motion_score > 0.22:
        return 0.85
    if motion_score > 0.16:
        return 0.9
    return 1.0


def apply_speed_factor(frames: list[Image.Image], factor: float) -> list[Image.Image]:
    if factor == 1.0:
        return frames
    target_length = max(8, int(round(len(frames) / max(factor, 0.01))))
    indices = np.linspace(0, len(frames) - 1, target_length)
    return [frames[int(round(index))] for index in indices]


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "true" if default else "false").strip().lower()
    return value in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _mask_center(alpha: np.ndarray, threshold: int) -> tuple[float, float]:
    ys, xs = np.where(alpha >= threshold)
    if len(xs) == 0:
        height, width = alpha.shape
        return width / 2.0, height / 2.0
    return float(xs.mean()), float(ys.mean())


def _shift_alpha(alpha: np.ndarray, dx: float, dy: float) -> np.ndarray:
    matrix = np.float32([[1.0, 0.0, dx], [0.0, 1.0, dy]])
    return cv2.warpAffine(
        alpha,
        matrix,
        (alpha.shape[1], alpha.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def _border_pixels(rgb: np.ndarray, border: int = 6) -> np.ndarray:
    border = max(1, min(border, min(rgb.shape[0], rgb.shape[1]) // 4))
    top = rgb[:border, :, :].reshape(-1, 3)
    bottom = rgb[-border:, :, :].reshape(-1, 3)
    left = rgb[:, :border, :].reshape(-1, 3)
    right = rgb[:, -border:, :].reshape(-1, 3)
    return np.concatenate([top, bottom, left, right], axis=0)


def _estimate_background_color(frames: list[Image.Image], border: int = 6) -> tuple[np.ndarray, float]:
    border_sets = []
    for frame in frames:
        rgb = np.asarray(frame.convert("RGB"), dtype=np.float32)
        border_sets.append(_border_pixels(rgb, border=border))
    samples = np.concatenate(border_sets, axis=0)
    median = np.median(samples, axis=0)
    distances = np.linalg.norm(samples - median, axis=1)
    return median.astype(np.float32), float(np.percentile(distances, 90))


def _remove_uniform_background(frames: list[Image.Image]) -> list[Image.Image] | None:
    if not frames:
        return []

    border = max(2, _env_int("WHITE_BG_BORDER", 6))
    min_brightness = max(0.0, min(_env_float("WHITE_BG_MIN_BRIGHTNESS", 235.0), 255.0))
    max_border_spread = max(0.0, _env_float("WHITE_BG_MAX_BORDER_SPREAD", 18.0))
    low_diff = max(0.0, _env_float("WHITE_BG_ALPHA_LOW_DIFF", 10.0))
    high_diff = max(low_diff + 1.0, _env_float("WHITE_BG_ALPHA_HIGH_DIFF", 28.0))
    feather_sigma = max(0.0, _env_float("WHITE_BG_FEATHER_SIGMA", 0.6))
    cleanup_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    background_color, border_spread = _estimate_background_color(frames, border=border)
    if float(background_color.mean()) < min_brightness or border_spread > max_border_spread:
        return None

    results: list[Image.Image] = []
    previous_binary: np.ndarray | None = None

    for frame in frames:
        rgba = np.asarray(frame.convert("RGBA"), dtype=np.uint8).copy()
        rgb = rgba[..., :3].astype(np.float32)
        diff = np.linalg.norm(rgb - background_color, axis=2)

        candidate_bg = (diff <= high_diff).astype(np.uint8)
        flood_mask = np.zeros((candidate_bg.shape[0] + 2, candidate_bg.shape[1] + 2), dtype=np.uint8)
        flood_source = candidate_bg.copy()
        cv2.floodFill(flood_source, flood_mask, (0, 0), 2)
        cv2.floodFill(flood_source, flood_mask, (candidate_bg.shape[1] - 1, 0), 2)
        cv2.floodFill(flood_source, flood_mask, (0, candidate_bg.shape[0] - 1), 2)
        cv2.floodFill(
            flood_source,
            flood_mask,
            (candidate_bg.shape[1] - 1, candidate_bg.shape[0] - 1),
            2,
        )
        background_mask = (flood_source == 2).astype(np.uint8)
        foreground_binary = (1 - background_mask).astype(np.uint8)
        foreground_binary = cv2.morphologyEx(foreground_binary, cv2.MORPH_CLOSE, cleanup_kernel, iterations=1)
        foreground_binary = cv2.morphologyEx(foreground_binary, cv2.MORPH_OPEN, cleanup_kernel, iterations=1)
        foreground_binary = _select_primary_component(foreground_binary, previous_binary)
        if foreground_binary.any():
            previous_binary = foreground_binary

        alpha = ((diff - low_diff) / max(high_diff - low_diff, 1e-6) * 255.0).clip(0, 255)
        alpha = np.where(foreground_binary > 0, alpha, 0).astype(np.float32)
        alpha = np.maximum(alpha, foreground_binary.astype(np.float32) * 255.0 * 0.85)
        if feather_sigma > 0.0:
            alpha = cv2.GaussianBlur(alpha, (0, 0), feather_sigma)
            alpha = np.where(cv2.dilate(foreground_binary, cleanup_kernel, iterations=1) > 0, alpha, 0)
        alpha[alpha < 1.0] = 0.0

        rgba[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        results.append(Image.fromarray(rgba, mode="RGBA"))

    return results


def _select_primary_component(binary: np.ndarray, previous_binary: np.ndarray | None = None) -> np.ndarray:
    normalized = (binary > 0).astype(np.uint8)
    if not normalized.any():
        return normalized

    component_count, labels, stats, centroids = cv2.connectedComponentsWithStats(normalized, connectivity=8)
    if component_count <= 2:
        return normalized

    previous = None
    previous_center = None
    if previous_binary is not None:
        previous = (previous_binary > 0).astype(np.uint8)
        if previous.any():
            previous_center = np.asarray(_mask_center(previous * 255, threshold=1), dtype=np.float32)

    best_label = 1
    best_score = float("-inf")
    for label in range(1, component_count):
        area = float(stats[label, cv2.CC_STAT_AREA])
        overlap = 0.0
        if previous is not None and previous.any():
            overlap = float(np.logical_and(labels == label, previous > 0).sum())
        distance_penalty = 0.0
        if previous_center is not None:
            current_center = centroids[label].astype(np.float32)
            distance_penalty = float(np.linalg.norm(current_center - previous_center))
        score = area + overlap * 3.5 - distance_penalty * 25.0
        if score > best_score:
            best_label = label
            best_score = score
    return (labels == best_label).astype(np.uint8)


def _stabilize_subject_frames(frames: list[Image.Image]) -> list[Image.Image]:
    if not frames:
        return []

    keep_primary_component = _env_bool("RMBG_KEEP_LARGEST_COMPONENT", True)
    component_threshold = max(1, _env_int("RMBG_ALPHA_COMPONENT_THRESHOLD", 20))
    cutoff_threshold = max(1, _env_int("RMBG_ALPHA_CUTOFF", 14))
    feather_sigma = max(0.0, _env_float("RMBG_ALPHA_FEATHER_SIGMA", 0.35))
    neighbor_weight = min(max(_env_float("RMBG_TEMPORAL_NEIGHBOR_WEIGHT", 0.2), 0.0), 0.4)
    alpha_floor = max(0, _env_int("RMBG_ALPHA_FLOOR", 24))
    alpha_gamma = max(1.0, _env_float("RMBG_ALPHA_GAMMA", 1.35))
    cleanup_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    expand_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    rgba_frames = [np.asarray(frame.convert("RGBA"), dtype=np.uint8).copy() for frame in frames]
    prepared_alpha: list[np.ndarray] = []
    prepared_binary: list[np.ndarray] = []
    previous_binary: np.ndarray | None = None

    for rgba in rgba_frames:
        alpha = rgba[..., 3]
        binary = (alpha >= component_threshold).astype(np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, cleanup_kernel, iterations=1)
        if keep_primary_component:
            binary = _select_primary_component(binary, previous_binary)
        masked_alpha = np.where(binary > 0, alpha, 0).astype(np.uint8)
        solid_binary = (masked_alpha >= cutoff_threshold).astype(np.uint8)
        prepared_alpha.append(masked_alpha.astype(np.float32))
        prepared_binary.append(solid_binary)
        if solid_binary.any():
            previous_binary = solid_binary

    centers = [_mask_center(alpha, cutoff_threshold) for alpha in prepared_alpha]
    stabilized: list[Image.Image] = []

    for index, rgba in enumerate(rgba_frames):
        alpha = prepared_alpha[index]
        center_x, center_y = centers[index]
        current_binary = prepared_binary[index]
        stable_binary = current_binary.copy()

        aligned_neighbor_votes = np.zeros_like(current_binary, dtype=np.uint8)
        for neighbor_offset in (-1, 1):
            neighbor_index = index + neighbor_offset
            if neighbor_index < 0 or neighbor_index >= len(prepared_alpha):
                continue
            neighbor_x, neighbor_y = centers[neighbor_index]
            shifted_binary = (
                _shift_alpha(prepared_binary[neighbor_index].astype(np.float32), center_x - neighbor_x, center_y - neighbor_y)
                >= 0.5
            ).astype(np.uint8)
            aligned_neighbor_votes = np.clip(aligned_neighbor_votes + shifted_binary, 0, 2)

        if neighbor_weight > 0.0:
            expanded_current = cv2.dilate(current_binary, expand_kernel, iterations=1)
            restored_binary = np.logical_and(aligned_neighbor_votes > 0, expanded_current > 0).astype(np.uint8)
            stable_binary = np.maximum(stable_binary, restored_binary)

        stable_binary = cv2.morphologyEx(stable_binary, cv2.MORPH_CLOSE, cleanup_kernel, iterations=1)
        stable_binary = cv2.morphologyEx(stable_binary, cv2.MORPH_OPEN, cleanup_kernel, iterations=1)
        if keep_primary_component:
            stable_binary = _select_primary_component(stable_binary, prepared_binary[index])

        stabilized_alpha = np.where(stable_binary > 0, alpha, 0).astype(np.float32)
        stabilized_alpha[stabilized_alpha < alpha_floor] = 0.0
        if alpha_gamma > 1.0:
            stabilized_alpha = np.power(stabilized_alpha / 255.0, alpha_gamma) * 255.0
        if feather_sigma > 0.0:
            stabilized_alpha = cv2.GaussianBlur(stabilized_alpha, (0, 0), feather_sigma)
            stabilized_alpha = np.where(cv2.dilate(stable_binary, cleanup_kernel, iterations=1) > 0, stabilized_alpha, 0)
        stabilized_alpha[stabilized_alpha < 1.0] = 0.0

        output = rgba.copy()
        output[..., 3] = np.clip(stabilized_alpha, 0, 255).astype(np.uint8)
        stabilized.append(Image.fromarray(output, mode="RGBA"))
    return stabilized


def _largest_component_ratio(binary: np.ndarray) -> float:
    normalized = (binary > 0).astype(np.uint8)
    if not normalized.any():
        return 1.0
    component_count, _, stats, _ = cv2.connectedComponentsWithStats(normalized, connectivity=8)
    if component_count <= 2:
        return 1.0
    areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float32)
    return float(areas.max() / max(areas.sum(), 1.0))


def evaluate_cutout_frames(frames: list[Image.Image]) -> dict:
    if not frames:
        return {
            "total_score": 0.0,
            "closure_alpha_score": 0.0,
            "closure_rgba_score": 0.0,
            "area_stability_score": 0.0,
            "solid_stability_score": 0.0,
            "center_stability_score": 0.0,
            "component_score": 0.0,
            "soft_edge_score": 0.0,
        }

    alpha_stack = np.stack([np.asarray(frame.getchannel("A"), dtype=np.float32) for frame in frames])
    rgba_stack = np.stack([np.asarray(frame.convert("RGBA"), dtype=np.float32) for frame in frames])
    binary_stack = alpha_stack >= 16.0
    solid_stack = alpha_stack >= 200.0

    areas = binary_stack.sum(axis=(1, 2)).astype(np.float32)
    solid_areas = solid_stack.sum(axis=(1, 2)).astype(np.float32)
    width = float(alpha_stack.shape[2])
    height = float(alpha_stack.shape[1])

    centers_x = []
    centers_y = []
    component_ratios = []
    soft_ratios = []
    for alpha, binary in zip(alpha_stack, binary_stack, strict=False):
        centers_x.append(_mask_center(alpha, threshold=16)[0])
        centers_y.append(_mask_center(alpha, threshold=16)[1])
        component_ratios.append(_largest_component_ratio(binary.astype(np.uint8)))
        foreground_pixels = max(float(binary.sum()), 1.0)
        soft_pixels = float(np.logical_and(alpha > 0.0, alpha < 192.0).sum())
        soft_ratios.append(soft_pixels / foreground_pixels)

    closure_alpha_score = 1.0 - min(float(np.abs(alpha_stack[0] - alpha_stack[-1]).mean() / 255.0), 1.0)
    closure_rgba_score = 1.0 - min(float(np.abs(rgba_stack[0] - rgba_stack[-1]).mean() / 255.0), 1.0)
    area_stability_score = 1.0 - min(float(np.std(areas) / max(np.mean(areas), 1.0)), 1.0)
    solid_stability_score = 1.0 - min(float(np.std(solid_areas) / max(np.mean(solid_areas), 1.0)), 1.0)
    center_variation = (np.std(np.asarray(centers_x)) / max(width, 1.0)) + (
        np.std(np.asarray(centers_y)) / max(height, 1.0)
    )
    center_stability_score = 1.0 - min(float(center_variation / 0.35), 1.0)
    component_score = float(np.mean(component_ratios))
    soft_edge_score = 1.0 - min(float(np.mean(soft_ratios) / 0.35), 1.0)

    total_score = 100.0 * (
        closure_alpha_score * 0.30
        + closure_rgba_score * 0.18
        + area_stability_score * 0.16
        + solid_stability_score * 0.12
        + center_stability_score * 0.10
        + component_score * 0.08
        + soft_edge_score * 0.06
    )
    return {
        "total_score": float(total_score),
        "closure_alpha_score": float(closure_alpha_score),
        "closure_rgba_score": float(closure_rgba_score),
        "area_stability_score": float(area_stability_score),
        "solid_stability_score": float(solid_stability_score),
        "center_stability_score": float(center_stability_score),
        "component_score": float(component_score),
        "soft_edge_score": float(soft_edge_score),
        "alpha_first_last_mean_abs_diff": float(np.abs(alpha_stack[0] - alpha_stack[-1]).mean()),
        "rgba_first_last_mean_abs_diff": float(np.abs(rgba_stack[0] - rgba_stack[-1]).mean()),
        "alpha_area_mean": float(np.mean(areas)),
        "alpha_area_std": float(np.std(areas)),
        "solid_area_mean": float(np.mean(solid_areas)),
        "solid_area_std": float(np.std(solid_areas)),
        "soft_edge_ratio_mean": float(np.mean(soft_ratios)),
        "largest_component_ratio_mean": float(np.mean(component_ratios)),
    }


def remove_background(
    frames: list[Image.Image],
    model_name: str,
    allow_white_key: bool | None = None,
) -> list[Image.Image]:
    from rembg import new_session, remove

    use_white_key = _env_bool("WHITE_BG_KEY_ENABLED", True) if allow_white_key is None else allow_white_key
    if use_white_key:
        keyed_frames = _remove_uniform_background(frames)
        if keyed_frames is not None:
            return keyed_frames

    session = new_session(model_name)
    result: list[Image.Image] = []
    for frame in frames:
        buffer = io.BytesIO()
        frame.convert("RGBA").save(buffer, format="PNG")
        subject_data = remove(buffer.getvalue(), session=session)
        result.append(Image.open(io.BytesIO(subject_data)).convert("RGBA"))
    return _stabilize_subject_frames(result)


def find_best_loop_window(
    frames: list[Image.Image],
    min_window: int = 12,
    max_window: int = 96,
) -> tuple[int, int, float]:
    frame_count = len(frames)
    if frame_count <= min_window:
        return 0, frame_count, 0.0

    signatures = [_frame_signature(frame) for frame in frames]
    step_motion = [0.0]
    for index in range(1, frame_count):
        step_motion.append(float(np.abs(signatures[index] - signatures[index - 1]).mean()))
    motion_prefix = np.cumsum(step_motion, dtype=np.float64)

    best_start = 0
    best_end = min(frame_count, max_window)
    best_score = -1.0
    window_limit = min(frame_count, max_window)

    for start in range(0, max(1, frame_count - min_window), 2):
        end_max = min(frame_count, start + window_limit)
        for end in range(start + min_window, end_max, 2):
            closure = float(max(0.0, 1.0 - np.abs(signatures[start] - signatures[end - 1]).mean()))
            transitions = max(1, end - start - 1)
            motion = float((motion_prefix[end - 1] - motion_prefix[start]) / transitions * 4.0)
            score = closure * 0.7 + min(motion, 1.0) * 0.3
            if score > best_score:
                best_start = start
                best_end = end
                best_score = score
    return best_start, best_end, float(best_score)


def resample_frames(frames: list[Image.Image], frame_count: int) -> list[Image.Image]:
    if len(frames) == frame_count:
        return frames
    indices = np.linspace(0, len(frames) - 1, frame_count)
    return [frames[int(round(index))] for index in indices]


def fit_to_canvas(frame: Image.Image, size: int) -> Image.Image:
    contained = ImageOps.contain(frame.convert("RGBA"), (size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    x = (size - contained.width) // 2
    y = (size - contained.height) // 2
    canvas.paste(contained, (x, y), contained)
    return canvas


def save_frames(frames: list[Image.Image], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for index, frame in enumerate(frames, start=1):
        path = output_dir / f"frame_{index:02d}.png"
        frame.save(path)
        paths.append(path)
    return paths


def write_webp(
    frames: list[Image.Image],
    output_path: Path,
    fps: int,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    quality = max(1, min(_env_int("WEBP_QUALITY", 68), 100))
    compression_level = max(0, min(_env_int("WEBP_COMPRESSION_LEVEL", 6), 6))
    lossless = _env_bool("WEBP_LOSSLESS", False)
    with tempfile.TemporaryDirectory(prefix="webp_frames_") as temp_dir:
        temp_path = Path(temp_dir)
        for index, frame in enumerate(frames, start=1):
            frame_path = temp_path / f"frame_{index:04d}.png"
            frame.convert("RGBA").save(frame_path)
        command = [
            ffmpeg_exe,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-framerate",
            str(fps),
            "-i",
            str(temp_path / "frame_%04d.png"),
            "-loop",
            "0",
            "-an",
            "-c:v",
            "libwebp_anim",
            "-lossless",
            "1" if lossless else "0",
            "-quality",
            str(quality),
            "-compression_level",
            str(compression_level),
            "-pix_fmt",
            "yuva420p",
            str(output_path),
        ]
        subprocess.run(command, check=True, capture_output=True)
    return output_path


def write_mp4(
    frames: list[Image.Image],
    output_path: Path,
    fps: int,
    background: tuple[int, int, int] = (0, 0, 0),
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(output_path, fps=fps, codec="libx264", format="FFMPEG") as writer:
        for frame in frames:
            writer.append_data(np.asarray(compose_on_background(frame, background)))
    return output_path


def write_sprite_sheet(
    frames: list[Image.Image],
    output_path: Path,
    columns: int = 6,
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    width, height = frames[0].size
    rows = int(math.ceil(len(frames) / columns))
    sheet = Image.new("RGBA", (columns * width, rows * height), (0, 0, 0, 0))
    for index, frame in enumerate(frames):
        x = (index % columns) * width
        y = (index // columns) * height
        sheet.paste(frame, (x, y), frame)
    sheet.save(output_path)
    return output_path
