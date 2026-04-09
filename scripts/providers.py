from __future__ import annotations

import base64
import concurrent.futures
import json
import mimetypes
import time
from dataclasses import dataclass, field
from pathlib import Path

import jwt
import requests
from google import genai
from google.genai import types


def _guess_mime_type(path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(path.name)
    return mime_type or "application/octet-stream"


def _strip_json_fence(text: str) -> str:
    payload = text.strip()
    if payload.startswith("```"):
        lines = payload.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        payload = "\n".join(lines).strip()
    return payload


def download_file(url: str, output_path: Path, timeout: int = 180) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(f"{output_path.suffix}.part")
    if temp_path.exists():
        temp_path.unlink()
    bytes_written = 0
    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            with temp_path.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
                        bytes_written += len(chunk)
        if bytes_written <= 0:
            raise RuntimeError(f"Downloaded empty file from {url}")
        temp_path.replace(output_path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise
    return output_path


@dataclass
class VideoCandidate:
    provider: str
    model: str
    variation: str
    prompt: str
    video_path: Path
    metadata: dict = field(default_factory=dict)


class GeminiClient:
    def __init__(self, api_key: str, image_model: str, judge_model: str) -> None:
        self.client = genai.Client(api_key=api_key)
        self.image_model = image_model
        self.judge_model = judge_model

    def generate_first_frame(
        self,
        reference_image: Path,
        prompt: str,
        output_path: Path,
        timeout_seconds: int = 100,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        image_part = types.Part.from_bytes(
            data=reference_image.read_bytes(),
            mime_type=_guess_mime_type(reference_image),
        )
        response = self._call_with_timeout(
            lambda: self.client.models.generate_content(
                model=self.image_model,
                contents=[prompt, image_part],
                config=types.GenerateContentConfig(
                    response_modalities=["TEXT", "IMAGE"],
                    image_config=types.ImageConfig(image_size="2K"),
                ),
            ),
            timeout_seconds=timeout_seconds,
            timeout_message=f"Gemini first-frame generation timed out after {timeout_seconds}s.",
        )
        for candidate in response.candidates or []:
            if not candidate.content:
                continue
            for part in candidate.content.parts or []:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and inline_data.data:
                    output_path.write_bytes(inline_data.data)
                    return output_path
        raise RuntimeError("Gemini did not return an image for the first frame.")

    def _wait_for_file_ready(self, uploaded_file) -> object:
        while uploaded_file.state.name == "PROCESSING":
            time.sleep(5)
            uploaded_file = self.client.files.get(name=uploaded_file.name)
        if uploaded_file.state.name == "FAILED":
            raise RuntimeError(f"Gemini file processing failed: {uploaded_file.state}")
        return uploaded_file

    def _call_with_timeout(self, func, timeout_seconds: int, timeout_message: str):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func)
            try:
                return future.result(timeout=timeout_seconds)
            except concurrent.futures.TimeoutError as exc:
                future.cancel()
                raise TimeoutError(timeout_message) from exc

    def judge_video(self, video_path: Path, judge_prompt: str, timeout_seconds: int = 180) -> dict:
        uploaded_file = self._call_with_timeout(
            lambda: self.client.files.upload(file=str(video_path)),
            timeout_seconds=timeout_seconds,
            timeout_message=f"Gemini file upload timed out after {timeout_seconds}s.",
        )
        uploaded_file = self._call_with_timeout(
            lambda: self._wait_for_file_ready(uploaded_file),
            timeout_seconds=timeout_seconds,
            timeout_message=f"Gemini file processing timed out after {timeout_seconds}s.",
        )
        response = self._call_with_timeout(
            lambda: self.client.models.generate_content(
                model=self.judge_model,
                contents=[uploaded_file, judge_prompt],
            ),
            timeout_seconds=timeout_seconds,
            timeout_message=f"Gemini judge generation timed out after {timeout_seconds}s.",
        )
        payload = _strip_json_fence(response.text or "")
        try:
            return json.loads(payload)
        except json.JSONDecodeError:
            return {"raw_response": response.text or "", "overall_score": 50}


class KlingClient:
    def __init__(self, access_key: str, secret_key: str, base_url: str) -> None:
        self.access_key = access_key
        self.secret_key = secret_key
        self.base_url = base_url.rstrip("/")

    def _generate_token(self) -> str:
        now = int(time.time())
        payload = {"iss": self.access_key, "exp": now + 1800, "nbf": now - 5}
        return jwt.encode(payload, self.secret_key, algorithm="HS256")

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._generate_token()}",
        }

    def _encode_image(self, image_path: Path) -> str:
        return base64.b64encode(image_path.read_bytes()).decode("utf-8")

    def generate_video(
        self,
        image_path: Path,
        prompt: str,
        output_path: Path,
        model: str = "kling-v3",
        duration: int = 5,
        mode: str = "std",
        sound: str = "off",
        polling_interval: int = 5,
        max_retries: int = 120,
    ) -> Path:
        payload = {
            "model_name": model,
            "prompt": prompt,
            "duration": str(duration),
            "mode": mode,
            "sound": sound,
            "image": self._encode_image(image_path),
        }
        response = requests.post(
            f"{self.base_url}/v1/videos/image2video",
            headers=self._headers(),
            json=payload,
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        task_id = result.get("data", {}).get("task_id")
        if not task_id:
            raise RuntimeError(f"Kling task creation failed: {result}")

        for _ in range(max_retries):
            task_response = requests.get(
                f"{self.base_url}/v1/videos/image2video/{task_id}",
                headers=self._headers(),
                timeout=120,
            )
            task_response.raise_for_status()
            task_data = task_response.json().get("data", {})
            status = task_data.get("task_status")
            if status == "succeed":
                videos = task_data.get("task_result", {}).get("videos", [])
                if not videos or not videos[0].get("url"):
                    raise RuntimeError(f"Kling task succeeded without video url: {task_data}")
                return download_file(videos[0]["url"], output_path)
            if status == "failed":
                raise RuntimeError(task_data.get("task_status_msg", "Kling task failed"))
            time.sleep(polling_interval)
        raise TimeoutError(f"Kling task timed out: {task_id}")


class DoubaoSeedanceClient:
    def __init__(self, api_key: str, base_url: str, default_model: str) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.default_model = default_model

    def _headers(self) -> dict:
        return {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def _image_data_url(self, image_path: Path) -> str:
        mime_type = _guess_mime_type(image_path)
        payload = base64.b64encode(image_path.read_bytes()).decode("utf-8")
        return f"data:{mime_type};base64,{payload}"

    def generate_video(
        self,
        image_path: Path,
        prompt: str,
        output_path: Path,
        duration: int = 5,
        model: str | None = None,
        quality: str = "720p",
        ratio: str = "adaptive",
        camera_fixed: bool = False,
        watermark: bool = False,
        polling_interval: int = 5,
        max_retries: int = 120,
    ) -> Path:
        params_str = (
            f"--resolution {quality} "
            f"--ratio {ratio} "
            f"--dur {duration} "
            f"--camerafixed {str(camera_fixed).lower()} "
            f"--watermark {str(watermark).lower()}"
        )
        body = {
            "model": model or self.default_model,
            "content": [
                {"type": "text", "text": f"{prompt} {params_str}".strip()},
                {"type": "image_url", "image_url": {"url": self._image_data_url(image_path)}},
            ],
        }
        response = requests.post(
            f"{self.base_url}/contents/generations/tasks",
            headers=self._headers(),
            json=body,
            timeout=120,
        )
        response.raise_for_status()
        result = response.json()
        task_id = result.get("id")
        if not task_id:
            raise RuntimeError(f"Doubao task creation failed: {result}")

        for _ in range(max_retries):
            task_response = requests.get(
                f"{self.base_url}/contents/generations/tasks/{task_id}",
                headers=self._headers(),
                timeout=120,
            )
            task_response.raise_for_status()
            task_data = task_response.json()
            status = task_data.get("status")
            if status == "succeeded":
                content = task_data.get("content", {})
                video_url = content.get("video_url")
                if not video_url:
                    raise RuntimeError(f"Doubao task succeeded without video url: {task_data}")
                return download_file(video_url, output_path)
            if status in {"failed", "canceled"}:
                raise RuntimeError(f"Doubao task {status}: {task_data}")
            time.sleep(polling_interval)
        raise TimeoutError(f"Doubao task timed out: {task_id}")
