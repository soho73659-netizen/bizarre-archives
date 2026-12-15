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

from pipeline import assemble, captions, script_gen, tts, visuals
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

    # 3. Visuals ----------------------------------------------------------------
    images = visuals.get_scene_visuals(cfg, script["scenes"], work / "images")

    # 4. Segments ---------------------------------------------------------------
    segments = []
    for i, (img, dur) in enumerate(zip(images, durations)):
        seg = work / f"seg_{i:02d}.mp4"
        assemble.build_segment(img, dur + 0.25, seg, width, height, fps)
        segments.append(seg)
    silent = assemble.concat_video(segments, work / "silent.mp4")
    print("[3/6] visual timeline built")

    # 5. Audio + captions, then final mux ---------------------------------------
    voice_track = assemble.build_audio(audio_paths, work / "voice.wav")
    ass = captions.build_ass(words, work / "captions.ass", width, height,
                             font=cfg["captions_font"])
    out = out_dir / "short.mp4"
    assemble.finalize(silent, voice_track, ass, out,
                      music_dir=ROOT / "assets" / "music",
                      music_volume=cfg["music_volume"])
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
