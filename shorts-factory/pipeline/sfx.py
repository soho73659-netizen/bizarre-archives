"""Free sound design: synthesize whoosh / impact SFX with ffmpeg.

No sound libraries and no copyrighted assets - every effect is generated on the
spot from tonal/noise sources, so it stays 100% free and license-clean.

Effects come in two flavours so they match the story: a soft, breathy sweep for
calm scenes (wonder / mystery) and a harder, snappier hit for tense ones
(tense / disaster / dark). Pick the right one per scene with `whoosh_for()` /
`impact_for()`, feeding it a mood from `music.scene_mood()`.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

# moods that should sound gentle; everything else is treated as "hard"
_SOFT = {"wonder", "mystery"}

# noise sweep: slow/round for calm, fast/bright for tense
_WHOOSH = {
    "soft": {
        "src": "anoisesrc=d=0.75:c=pink:a=0.6",
        "af": "highpass=f=500,lowpass=f=3600,"
              "afade=t=in:st=0:d=0.28,afade=t=out:st=0.40:d=0.35,volume=1.1",
    },
    "hard": {
        "src": "anoisesrc=d=0.55:c=pink:a=0.95",
        "af": "highpass=f=320,lowpass=f=6000,"
              "afade=t=in:st=0:d=0.06,afade=t=out:st=0.22:d=0.33,volume=2.0",
    },
}

# low thump: softer/lower for calm, louder/sharper for tense
_IMPACT = {
    "soft": {
        "src": "sine=frequency=72:duration=0.9",
        "af": "afade=t=out:st=0.06:d=0.8,volume=1.3,aecho=0.8:0.75:80:0.30",
    },
    "hard": {
        "src": "sine=frequency=52:duration=0.9",
        "af": "afade=t=out:st=0.04:d=0.85,volume=2.4,aecho=0.8:0.75:60:0.40",
    },
}


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def _tone(mood: str) -> str:
    """Map a story mood to an SFX flavour."""
    return "soft" if (mood or "").lower() in _SOFT else "hard"


def _render(name: str, spec: dict, out_dir: Path) -> Path:
    """Synthesize one effect once, then reuse it."""
    path = out_dir / f"{name}.wav"
    if not path.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
        _run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", spec["src"],
            "-af", spec["af"], "-ac", "2", "-ar", "44100", str(path),
        ])
    return path


def whoosh_for(mood: str, out_dir: Path) -> Path:
    """Transition sweep tuned to the mood (soft for calm, hard for tense)."""
    tone = _tone(mood)
    return _render(f"whoosh_{tone}", _WHOOSH[tone], out_dir)


def impact_for(mood: str, out_dir: Path) -> Path:
    """Hook thump tuned to the mood (soft for calm, hard for tense)."""
    tone = _tone(mood)
    return _render(f"boom_{tone}", _IMPACT[tone], out_dir)


def ensure(out_dir: Path) -> dict[str, Path]:
    """Back-compat: hard-tone whoosh + boom (callers should prefer *_for())."""
    return {"whoosh": whoosh_for("tense", out_dir),
            "boom": impact_for("tense", out_dir)}
