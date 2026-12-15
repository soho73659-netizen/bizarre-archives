"""Configuration loading: config.yml values merged with environment variables."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

DEFAULTS = {
    "topic": "",
    "voice": "en-US-GuyNeural",
    "rate": "+0%",
    "scenes": 6,
    "width": 1080,
    "height": 1920,
    "fps": 30,
    "captions_font": "DejaVu Sans",
    "music": True,
    "music_dynamic": True,
    "music_volume": 0.10,
    "clip_len": 2.6,
    "sfx": True,
    "sfx_volume": 0.5,
    "output": "",
}


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


class Config:
    def __init__(self, path: str | Path | None = None, topic: str | None = None):
        data = dict(DEFAULTS)
        cfg_path = Path(path) if path else ROOT / "config.yml"
        if cfg_path.exists():
            loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            data.update({k: v for k, v in loaded.items() if v is not None})

        # Explicit CLI topic > TOPIC env > config file
        if topic:
            data["topic"] = topic
        elif _env("TOPIC"):
            data["topic"] = _env("TOPIC")

        self._d = data

        # Free API keys (all optional)
        self.groq_key = _env("GROQ_API_KEY")
        self.gemini_key = _env("GEMINI_API_KEY")
        self.pexels_key = _env("PEXELS_API_KEY")
        self.pixabay_key = _env("PIXABAY_API_KEY")

        # YouTube auto-upload (all optional)
        self.yt_client_id = _env("YT_CLIENT_ID")
        self.yt_client_secret = _env("YT_CLIENT_SECRET")
        self.yt_refresh_token = _env("YT_REFRESH_TOKEN")
        self.yt_privacy = _env("YT_PRIVACY", "private")
        self.upload = _env("UPLOAD_TO_YOUTUBE", "false").lower() in ("1", "true", "yes")

    def __getitem__(self, key):
        return self._d[key]

    def get(self, key, default=None):
        return self._d.get(key, default)

    @property
    def has_youtube(self) -> bool:
        return bool(self.yt_client_id and self.yt_client_secret and self.yt_refresh_token)
