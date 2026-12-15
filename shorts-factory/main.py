"""End-to-end entry point: script -> voice -> visuals -> captions -> MP4 -> (upload).

Run:  python main.py                     # auto topic, full pipeline
      python main.py --topic "The Dyatlov Pass incident"
      python main.py --topic "..." --no-upload
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from pipeline import assemble, captions, music, script_gen, sfx, tts, visuals
from pipeline.config import ROOT, Config


def build(cfg: Config, upload: bool) -> Path:
    work = ROOT / "work"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    out_dir = Path(cfg.get("output") or (ROOT / "out")).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    voice, rate = cfg["voice"], cfg["rate"]
    width, height, fps = cfg["width"], cfg["height"], cfg["fps"]
    clip_len = float(cfg.get("clip_len") or 2.6)

    # 1. Script -----------------------------------------------------------------
    script = script_gen.generate(cfg)
    print(f"[1/6] script ready: {script['title']} ({len(script['scenes'])} scenes)")

    # 2. Voiceover (per scene) + word timings -----------------------------------
    audio_paths: list[Path] = []
    durations: list[float] = []
    words: list[dict] = []
    offset = 0.0
    for i, scene in enumerate(script["scenes"]):
        mp3 = work / f"voice_{i:02d}.mp3"
        w = tts.synth_scene(scene["text"], voice, rate, mp3)
        dur = tts.duration(mp3)
        for tok in w:
            tok["start"] += offset
            tok["end"] += offset
        words.extend(w)
        audio_paths.append(mp3)
        durations.append(dur)
        offset += dur
    print(f"[2/6] voiceover done ({offset:.1f}s total)")

    # 3-4. Visuals: several moving cuts per scene, then concat -------------------
    media_dir = work / "media"
    used: set = set()
    segments: list[Path] = []
    cut_times: list[float] = []
    cut_moods: list[str] = []
    moods = [music.scene_mood(s.get("text", "")) for s in script["scenes"]]
    t = 0.0
    direction = 1
    for i, (scene, dur) in enumerate(zip(script["scenes"], durations)):
        scene_len = dur + 0.25
        cuts = max(1, int(round(scene_len / clip_len)))
        media = visuals.get_media_for_scene(cfg, scene, cuts, media_dir, f"s{i}", used)
        cut = scene_len / cuts
        for j in range(cuts):
            seg = work / f"seg_{i:02d}_{j:02d}.mp4"
            assemble.build_segment(media[j], cut, seg, width, height, fps, direction)
            direction = -direction
            if not (i == 0 and j == 0):
                cut_times.append(t)
                cut_moods.append(moods[i])
            segments.append(seg)
            t += cut
    silent = assemble.concat_video(segments, work / "silent.mp4")
    print(f"[3/6] visual timeline built ({len(segments)} cuts, {t:.1f}s)")

    # 5. Audio + captions, then final mux ---------------------------------------
    voice_track = assemble.build_audio(audio_paths, work / "voice.wav")
    ass = captions.build_ass(words, work / "captions.ass", width, height,
                             font=cfg["captions_font"])

    sfx_events: list[tuple[Path, int]] = []
    if cfg.get("sfx", True):
        sfx_dir = work / "sfx"
        hook_mood = moods[0] if moods else "mystery"
        sfx_events.append((sfx.impact_for(hook_mood, sfx_dir), 60))
        sfx_events.extend(
            (sfx.whoosh_for(mood, sfx_dir), int(ct * 1000))
            for mood, ct in zip(cut_moods, cut_times)
        )

    # background music: your own track wins, otherwise build/pick a bed
    track = assemble._pick_music(ROOT / "assets" / "music")
    if track is not None:
        print(f"[music] using your track: {track.name}")
    elif cfg.get("music", True):
        scene_lens = [d + 0.25 for d in durations]
        if cfg.get("music_dynamic", True):
            track, moods = music.build_score(script["scenes"], scene_lens, work / "music")
            print(f"[music] dynamic score: {' -> '.join(moods)}")
        else:
            mood = music.detect_mood(script)
            track = music.ensure(mood, work / "music")
            print(f"[music] built-in '{mood}' bed: {track.name}")

    out = out_dir / "short.mp4"
    assemble.finalize(silent, voice_track, ass, out,
                      music=track,
                      music_volume=cfg["music_volume"],
                      sfx_events=sfx_events,
                      sfx_volume=cfg["sfx_volume"])
    print(f"[4/6] rendered {out}")

    # 6. Metadata + optional upload --------------------------------------------
    (out_dir / "short.json").write_text(
        json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    if upload and cfg.upload and cfg.has_youtube:
        try:
            from pipeline import upload_youtube
            upload_youtube.upload(out, script, cfg)
        except Exception as exc:  # noqa: BLE001
            print(f"[!] upload failed: {exc}")
    elif upload and cfg.upload:
        print("[!] UPLOAD_TO_YOUTUBE set but YouTube credentials are incomplete")

    print(f"[5/6] title: {script['title']}")
    print(f"[6/6] done -> {out}")
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Free automated YouTube Shorts pipeline")
    parser.add_argument("--topic", default=None, help="topic; blank = auto-pick")
    parser.add_argument("--config", default=None, help="path to config.yml")
    parser.add_argument("--no-upload", action="store_true", help="never upload")
    args = parser.parse_args()

    cfg = Config(path=args.config, topic=args.topic)
    build(cfg, upload=not args.no_upload)
    return 0


if __name__ == "__main__":
    sys.exit(main())
