"""Text-to-speech using edge-tts (free Microsoft neural voices, no API key).

We synthesise each scene separately. That gives us:
  * one audio file per scene (so every visual matches its narration exactly), and
  * word-level timings straight from edge-tts (so captions need no Whisper model).
"""
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path

import edge_tts


def _proxy() -> str | None:
    """Honour a proxy if the environment provides one (needed in sandboxes/CI)."""
    return (
        os.getenv("HTTPS_PROXY")
        or os.getenv("https_proxy")
        or os.getenv("ALL_PROXY")
        or os.getenv("all_proxy")
        or None
    )


async def _synth(text: str, voice: str, rate: str, out_path: Path) -> list[dict]:
    communicate = edge_tts.Communicate(
        text, voice, rate=rate, boundary="WordBoundary",
        proxy=_proxy(), connect_timeout=30,
    )
    words: list[dict] = []
    with open(out_path, "wb") as fh:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                fh.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                start = chunk["offset"] / 1e7
                words.append(
                    {
                        "start": start,
                        "end": start + chunk["duration"] / 1e7,
                        "word": chunk["text"],
                    }
                )
    return words


def synth_scene(text: str, voice: str, rate: str, out_path: Path) -> list[dict]:
    return asyncio.run(_synth(text, voice, rate, out_path))


def duration(path: Path) -> float:
    """Media duration in seconds via ffprobe."""
    out = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    return float(out)
