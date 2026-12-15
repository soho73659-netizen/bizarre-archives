"""Video assembly with ffmpeg: clip segments, concat, captions, audio mix."""
from __future__ import annotations

import subprocess
from pathlib import Path


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=cwd)


def build_segment(media: dict, duration: float, out: Path, width: int, height: int,
                  fps: int, direction: int = 1) -> Path:
    """One media item -> a 9:16 clip of `duration` seconds.

    Video media is scaled/cropped (and looped if shorter than the cut); still
    images get an alternating Ken-Burns zoom so every cut moves.
    """
    src = str(media["path"])

    if media.get("kind") == "video":
        vf = (
            f"scale={width}:{height}:force_original_aspect_ratio=increase,"
            f"crop={width}:{height},setsar=1,fps={fps}"
        )
        _run([
            "ffmpeg", "-y", "-stream_loop", "-1", "-i", src, "-t", f"{duration:.3f}",
            "-vf", vf, "-an", "-c:v", "libx264", "-preset", "veryfast",
            "-pix_fmt", "yuv420p", "-r", str(fps), str(out),
        ])
        return out

    frames = max(2, int(duration * fps))
    zoom = "min(zoom+0.0014,1.18)" if direction >= 0 else "max(1.001,1.18-0.0014*on)"
    vf = (
        f"scale={width}:{height}:force_original_aspect_ratio=increase,"
        f"crop={width}:{height},"
        f"zoompan=z='{zoom}':d={frames}:x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)'"
        f":s={width}x{height}:fps={fps}"
    )
    _run([
        "ffmpeg", "-y", "-loop", "1", "-i", src, "-t", f"{duration:.3f}",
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
             music: Path | None = None, music_dir: Path | None = None,
             music_volume: float = 0.10,
             sfx_events: list[tuple[Path, int]] | None = None,
             sfx_volume: float = 0.5) -> Path:
    """Mux silent video + voiceover, burn captions, mix music + SFX.

    `music` is used if given, otherwise the first track found in `music_dir`.
    """
    music = music or _pick_music(music_dir)
    sfx_events = sfx_events or []
    v, a, o = str(video.resolve()), str(audio.resolve()), str(out.resolve())

    inputs = ["-i", v, "-i", a]
    parts = ["[1:a]volume=1.0[voice]"]
    mix = ["[voice]"]
    idx = 2

    if music:
        inputs += ["-i", str(music.resolve())]
        parts.append(f"[{idx}:a]volume={music_volume},aloop=loop=-1:size=2e9[bg]")
        mix.append("[bg]")
        idx += 1

    for i, (sfx_path, delay_ms) in enumerate(sfx_events):
        inputs += ["-i", str(Path(sfx_path).resolve())]
        parts.append(f"[{idx}:a]volume={sfx_volume},adelay={delay_ms}|{delay_ms}[sfx{i}]")
        mix.append(f"[sfx{i}]")
        idx += 1

    common = [
        "-vf", f"ass={ass.name}",
        "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", o,
    ]

    if len(mix) > 1:
        parts.append(f"{''.join(mix)}amix=inputs={len(mix)}:duration=first:normalize=0[aout]")
        _run(["ffmpeg", "-y", *inputs, "-filter_complex", ";".join(parts),
              "-map", "0:v", "-map", "[aout]", *common], cwd=ass.parent)
    else:
        _run(["ffmpeg", "-y", *inputs, "-map", "0:v", "-map", "1:a", *common],
             cwd=ass.parent)
    return out
