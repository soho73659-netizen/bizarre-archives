"""Free sound design: synthesize whoosh / impact SFX with ffmpeg.

No sound libraries and no copyrighted assets - every effect is generated on the
spot from tonal/noise sources, so it stays 100% free and license-clean.
"""
from __future__ import annotations

import subprocess
from pathlib import Path


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def ensure(out_dir: Path) -> dict[str, Path]:
    """Create the SFX wavs if missing and return their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    whoosh = out_dir / "whoosh.wav"
    boom = out_dir / "boom.wav"

    if not whoosh.exists():
        # short filtered noise sweep = transition "swoosh"
        _run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "anoisesrc=d=0.65:c=pink:a=0.9",
            "-af",
            "highpass=f=350,lowpass=f=5200,"
            "afade=t=in:st=0:d=0.10,afade=t=out:st=0.30:d=0.35,volume=1.6",
            "-ac", "2", "-ar", "44100", str(whoosh),
        ])
    if not boom.exists():
        # low sine thump with a touch of echo = hook "impact"
        _run([
            "ffmpeg", "-y", "-f", "lavfi", "-i", "sine=frequency=58:duration=0.8",
            "-af",
            "afade=t=out:st=0.05:d=0.7,volume=2.0,aecho=0.8:0.75:70:0.35",
            "-ac", "2", "-ar", "44100", str(boom),
        ])
    return {"whoosh": whoosh, "boom": boom}
