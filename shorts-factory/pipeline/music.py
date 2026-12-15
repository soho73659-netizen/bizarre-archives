"""Built-in background music, generated on the fly with ffmpeg.

Nothing is downloaded and nothing is copyrighted: each "track" is a slow ambient
pad synthesised from a chord of sine tones plus tremolo, low-pass and reverb.

Tracks are grouped by MOOD. The script's wording is scanned to pick a mood, and
one of that mood's variants is chosen at random, so the bed matches the story and
never repeats the exact same file run to run.
"""
from __future__ import annotations

import random
import subprocess
from pathlib import Path

DURATION = 20.0

_MINOR = [0, 3, 7]
_MIN_ADD = [0, 3, 7, 12]
_MIN6 = [0, 3, 7, 9]
_MIN7 = [0, 3, 7, 10]
_MAJOR = [0, 4, 7]
_MAJ_ADD = [0, 4, 7, 12]
_SUS2 = [0, 2, 7]

# each mood has two variants (different root / chord) for variety
MOOD_SPECS: dict[str, list[dict]] = {
    "tense": [
        {"root": 110.00, "intervals": _MINOR, "tremolo": 0.20, "lowpass": 900, "echo": 150},
        {"root": 98.00, "intervals": _MIN_ADD, "tremolo": 0.16, "lowpass": 1100, "echo": 180},
    ],
    "disaster": [
        {"root": 87.31, "intervals": _MINOR, "tremolo": 0.12, "lowpass": 700, "echo": 220},
        {"root": 103.83, "intervals": _MIN_ADD, "tremolo": 0.14, "lowpass": 800, "echo": 240},
    ],
    "dark": [
        {"root": 82.41, "intervals": _MINOR, "tremolo": 0.10, "lowpass": 600, "echo": 260},
        {"root": 73.42, "intervals": _MIN6, "tremolo": 0.09, "lowpass": 560, "echo": 280},
    ],
    "mystery": [
        {"root": 138.59, "intervals": _MIN7, "tremolo": 0.22, "lowpass": 1600, "echo": 200},
        {"root": 130.81, "intervals": _MIN6, "tremolo": 0.20, "lowpass": 1500, "echo": 210},
    ],
    "wonder": [
        {"root": 146.83, "intervals": _SUS2, "tremolo": 0.26, "lowpass": 2200, "echo": 180},
        {"root": 174.61, "intervals": _MAJ_ADD, "tremolo": 0.30, "lowpass": 2600, "echo": 170},
    ],
}

_CUES = {
    "dark": ["death", "died", "dead", "killed", "kill", "tragedy", "tragic", "victim",
             "fatal", "grave", "corpse", "bodies", "buried"],
    "tense": ["missile", "war", "nuclear", "alarm", "attack", "threat", "danger",
              "crisis", "emergency", "seized", "invasion", "retaliate", "explosion",
              "explode", "weapon", "seconds"],
    "disaster": ["flood", "lake", "drain", "drained", "swallow", "swallowed", "sink",
                 "sank", "volcano", "eruption", "collapse", "earthquake", "storm",
                 "hurricane", "tsunami", "meltdown", "leak", "erupt"],
    "wonder": ["born", "appear", "appeared", "discover", "island", "survive", "survived",
               "miracle", "saved", "hope", "amazing", "newest", "scientists", "life",
               "suddenly"],
    "mystery": ["mystery", "mysterious", "secret", "unknown", "disappear", "disappeared",
                "vanish", "strange", "unexplained", "legend", "hidden", "puzzl"],
}


def _run(cmd: list[str]) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def detect_mood(script: dict) -> str:
    """Pick a mood from the script's wording."""
    text = " ".join(
        [script.get("title", ""), script.get("description", "")]
        + [s.get("text", "") for s in script.get("scenes", [])]
    ).lower()
    scores = {mood: sum(text.count(cue) for cue in cues) for mood, cues in _CUES.items()}
    best = max(scores, key=scores.get)
    if scores[best] == 0:
        return "mystery"
    # ties go to the first-declared meaningful mood
    top = [m for m, v in scores.items() if v == scores[best]]
    return "mystery" if len(top) > 1 else best


def _chord(root: float, intervals: list[int]) -> list[float]:
    return [round(root * (2 ** (i / 12.0)), 2) for i in intervals]


def _render(spec: dict, out: Path) -> None:
    freqs = _chord(spec["root"], spec["intervals"])
    inputs: list[str] = []
    for f in freqs:
        inputs += ["-f", "lavfi", "-i", f"sine=frequency={f}:duration={DURATION:.0f}"]
    n = len(freqs)
    chain = "".join(f"[{i}:a]" for i in range(n))
    fade_out = DURATION - 3
    fc = (
        f"{chain}amix=inputs={n}:normalize=0,volume=0.4,"
        f"tremolo=f={spec['tremolo']}:d=0.4,lowpass=f={spec['lowpass']},"
        f"aecho=0.8:0.8:{spec['echo']}:0.4,"
        f"afade=t=in:d=2.5,afade=t=out:st={fade_out:.0f}:d=3[a]"
    )
    _run(["ffmpeg", "-y", *inputs, "-filter_complex", fc, "-map", "[a]",
          "-ar", "44100", "-ac", "2", "-b:a", "128k", str(out)])


def ensure(mood: str, out_dir: Path) -> Path:
    """Render (once) and return a random track for the given mood."""
    specs = MOOD_SPECS.get(mood) or MOOD_SPECS["mystery"]
    out_dir.mkdir(parents=True, exist_ok=True)
    tracks = []
    for i, spec in enumerate(specs):
        path = out_dir / f"{mood}_{i}.mp3"
        if not path.exists():
            try:
                _render(spec, path)
            except Exception:  # noqa: BLE001
                continue
        if path.exists():
            tracks.append(path)
    if not tracks:  # last-resort silent bed so finalize never crashes
        silent = out_dir / "silent.mp3"
        if not silent.exists():
            _run(["ffmpeg", "-y", "-f", "lavfi", "-i",
                  f"anullsrc=r=44100:cl=stereo:d={DURATION:.0f}",
                  "-b:a", "64k", str(silent)])
        tracks = [silent]
    return random.choice(tracks)
