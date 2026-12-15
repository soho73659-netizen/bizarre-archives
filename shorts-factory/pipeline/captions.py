"""Build a burned-in caption file (.ass) from edge-tts word timings."""
from __future__ import annotations

import re
from pathlib import Path


def _ts(seconds: float) -> str:
    seconds = max(0.0, seconds)
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _fmt(word: str) -> str:
    """Highlight tokens that contain a digit (dates, numbers) in accent yellow."""
    if re.search(r"\d", word):
        return r"{\c&H00E5FF&}" + word + r"{\c&HFFFFFF&}"
    return word


def _group(words: list[dict], max_words: int = 4, max_chars: int = 20) -> list[list[dict]]:
    lines: list[list[dict]] = []
    cur: list[dict] = []
    for w in words:
        cur.append(w)
        text_len = len(" ".join(x["word"] for x in cur))
        ends_sentence = w["word"][-1:] in ".!?;:" if w["word"] else False
        if len(cur) >= max_words or text_len >= max_chars or ends_sentence:
            lines.append(cur)
            cur = []
    if cur:
        lines.append(cur)
    return lines


def build_ass(words: list[dict], out_path: Path, width: int, height: int,
              font: str = "DejaVu Sans", font_size: int = 88) -> Path:
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {width}
PlayResY: {height}
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{font},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,3,2,80,80,420,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    rows = []
    for line in _group(words):
        start = line[0]["start"]
        end = max(line[-1]["end"], start + 0.4)
        text = " ".join(_fmt(w["word"]) for w in line).replace("\n", " ").strip()
        rows.append(f"Dialogue: 0,{_ts(start)},{_ts(end)},Cap,,0,0,0,,{text}")

    out_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    return out_path
