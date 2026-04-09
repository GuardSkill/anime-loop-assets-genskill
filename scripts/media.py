from __future__ import annotations

import io
import math
from pathlib import Path

import cv2
import imageio.v2 as imageio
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


def remove_background(frames: list[Image.Image], model_name: str) -> list[Image.Image]:
    from rembg import new_session, remove

    session = new_session(model_name)
    result: list[Image.Image] = []
    for frame in frames:
        buffer = io.BytesIO()
        frame.convert("RGBA").save(buffer, format="PNG")
        subject_data = remove(buffer.getvalue(), session=session)
        result.append(Image.open(io.BytesIO(subject_data)).convert("RGBA"))
    return result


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
    duration_ms = int(round(1000 / fps))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rgba_frames = [frame.convert("RGBA") for frame in frames]
    rgba_frames[0].save(
        output_path,
        save_all=True,
        append_images=rgba_frames[1:],
        duration=duration_ms,
        loop=0,
        lossless=True,
        quality=100,
        method=6,
        format="WEBP",
    )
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
