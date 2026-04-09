from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv


SKILL_ROOT = Path(__file__).resolve().parents[1]
ASSETS_DIR = SKILL_ROOT / "assets"
REMBG_CACHE_DIR = ASSETS_DIR / "rembg-cache"


def load_skill_env() -> Path:
    env_path = SKILL_ROOT / ".env"
    load_dotenv(env_path, override=False)
    return env_path


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise EnvironmentError(f"Missing required environment variable: {name}")
    return value


def set_rembg_cache() -> Path:
    REMBG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("U2NET_HOME", str(REMBG_CACHE_DIR))
    os.environ.setdefault("XDG_CACHE_HOME", str(REMBG_CACHE_DIR))
    return REMBG_CACHE_DIR
