"""Video assembly with ffmpeg: Ken-Burns segments, concat, captions, audio mix."""
from __future__ import annotations

import subprocess
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=cwd)


def build_segment(image: Path, duration: float, out: Path, width: int, height: int, fps: int) -> Path:
    """One image -> a video clip with a slow Ken-Burns zoom (9:16)."""
    frames = max(2, int(duration * fps))
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"zoompan=z='min(zoom+0.0006,1.12)':d={frames}"
        f":x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':s={width}x{height}:fps={fps}"
    )
    _run([
        "ffmpeg", "-y", "-loop", "1", "-i", str(image), "-t", f"{duration:.3f}",
        "-vf", vf, "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-r", str(fps), str(out),
    ])
    return out


def _concat(items: list[Path], out: Path, list_name: str, mode: str) -> Path:
    list_path = out.parent / list_name
    list_path.write_text("".join(f"file '{p.name}'\n" for p in items), encoding="utf-8")
    _run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_path.name,
        "-c", mode, out.name,
    ], cwd=out.parent)
    return out


def concat_video(segments: list[Path], out: Path) -> Path:
    return _concat(segments, out, "_video_list.txt", "copy")


def build_audio(mp3_paths: list[Path], out_wav: Path) -> Path:
    wavs = []
    for mp3 in mp3_paths:
        wav = mp3.with_suffix(".wav")
        _run(["ffmpeg", "-y", "-i", str(mp3), "-ar", "44100", "-ac", "2", str(wav)])
        wavs.append(wav)
    return _concat(wavs, out_wav, "_audio_list.txt", "copy")


def _pick_music(music_dir: Path | None) -> Path | None:
    if not music_dir or not music_dir.exists():
        return None
    tracks = sorted(music_dir.glob("*.mp3")) + sorted(music_dir.glob("*.m4a"))
    return tracks[0] if tracks else None


def finalize(video: Path, audio: Path, ass: Path, out: Path,
             music_dir: Path | None = None, music_volume: float = 0.10) -> Path:
    """Mux silent video + voiceover, burn captions, optionally mix background music."""
    music = _pick_music(music_dir)
    v = str(video.resolve())
    a = str(audio.resolve())
    o = str(out.resolve())

    if music:
        filter_complex = (
            f"[1:a]volume=1.0[voice];"
            f"[2:a]volume={music_volume},aloop=loop=-1:size=2e9[bg];"
            f"[voice][bg]amix=inputs=2:duration=first:dropout_transition=0[aout]"
        )
        _run([
            "ffmpeg", "-y", "-i", v, "-i", a, "-i", str(music.resolve()),
            "-filter_complex", filter_complex,
            "-map", "0:v", "-map", "[aout]",
            "-vf", f"ass={ass.name}",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", o,
        ], cwd=ass.parent)
    else:
        _run([
            "ffmpeg", "-y", "-i", v, "-i", a,
            "-map", "0:v", "-map", "1:a",
            "-vf", f"ass={ass.name}",
            "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-shortest", o,
        ], cwd=ass.parent)
    return out
