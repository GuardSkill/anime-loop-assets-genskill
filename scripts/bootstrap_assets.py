from __future__ import annotations

import os
from pathlib import Path

from rembg import new_session

from env_utils import load_skill_env, set_rembg_cache


def get_model_path(model_name: str) -> Path:
    cache_dir = set_rembg_cache()
    return cache_dir / f"{model_name}.onnx"


def ensure_rembg_model(model_name: str | None = None) -> Path:
    load_skill_env()
    resolved_model_name = model_name or os.getenv("RMBG_MODEL", "isnet-anime")
    model_path = get_model_path(resolved_model_name)
    if model_path.exists():
        return model_path
    print(f"[bootstrap] downloading rembg model: {resolved_model_name}")
    new_session(resolved_model_name)
    if not model_path.exists():
        raise FileNotFoundError(f"rembg model download did not produce: {model_path}")
    return model_path


def main() -> None:
    cache_dir = set_rembg_cache()
    model_name = os.getenv("RMBG_MODEL", "isnet-anime")
    model_path = ensure_rembg_model(model_name)
    print(f"rembg model ready: {model_name}")
    print(f"cache dir: {cache_dir}")
    print(f"model path: {model_path}")


if __name__ == "__main__":
    main()
