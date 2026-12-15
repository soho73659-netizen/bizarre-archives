"""Scene visuals.

Priority order:
  1. Pexels free API (PEXELS_API_KEY)   - real vertical b-roll photos
  2. Pixabay free API (PIXABAY_API_KEY)
  3. Pillow fallback                    - generated gradient backgrounds, zero keys

Every image is returned normalised to the target size and 9:16 aspect.
"""
from __future__ import annotations

from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter

# Calm, documentary-ish gradient pairs (top, bottom)
PALETTE = [
    ((12, 26, 46), (36, 12, 40)),
    ((10, 34, 40), (6, 14, 30)),
    ((40, 18, 12), (12, 10, 24)),
    ((18, 14, 44), (8, 30, 34)),
    ((30, 30, 34), (10, 12, 20)),
    ((44, 20, 30), (16, 10, 22)),
]


def _fit(img: Image.Image, width: int, height: int) -> Image.Image:
    img = img.convert("RGB")
    scale = max(width / img.width, height / img.height)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.LANCZOS)
    left = (img.width - width) // 2
    top = (img.height - height) // 2
    return img.crop((left, top, left + width, top + height))


def _gradient(width: int, height: int, top, bottom) -> Image.Image:
    base = Image.new("RGB", (1, height))
    for y in range(height):
        t = y / max(1, height - 1)
        base.putpixel((0, y), tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3)))
    img = base.resize((width, height))
    # soft vignette so captions stay readable
    overlay = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(overlay)
    draw.ellipse(
        (-width, height * 0.18, width * 2, height * 1.5), fill=225
    )
    overlay = overlay.filter(ImageFilter.GaussianBlur(width // 6))
    dark = Image.new("RGB", (width, height), (0, 0, 0))
    return Image.composite(img, dark, overlay)


def _pexels(keyword: str, out_path: Path, width: int, height: int, key: str) -> bool:
    resp = requests.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": key},
        params={"query": keyword, "orientation": "portrait", "per_page": 1},
        timeout=60,
    )
    resp.raise_for_status()
    photos = resp.json().get("photos", [])
    if not photos:
        return False
    src = photos[0]["src"].get("large2x") or photos[0]["src"].get("original")
    with requests.get(src, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = out_path.with_suffix(".src")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(65536):
                fh.write(chunk)
    _fit(Image.open(tmp), width, height).save(out_path, quality=90)
    tmp.unlink(missing_ok=True)
    return True


def _pixabay(keyword: str, out_path: Path, width: int, height: int, key: str) -> bool:
    resp = requests.get(
        "https://pixabay.com/api/",
        params={
            "key": key, "q": keyword, "image_type": "photo",
            "orientation": "vertical", "per_page": 3, "safesearch": "true",
        },
        timeout=60,
    )
    resp.raise_for_status()
    hits = resp.json().get("hits", [])
    if not hits:
        return False
    src = hits[0].get("largeImageURL") or hits[0].get("webformatURL")
    with requests.get(src, stream=True, timeout=120) as r:
        r.raise_for_status()
        tmp = out_path.with_suffix(".src")
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(65536):
                fh.write(chunk)
    _fit(Image.open(tmp), width, height).save(out_path, quality=90)
    tmp.unlink(missing_ok=True)
    return True


def get_scene_visuals(cfg, scenes: list[dict], out_dir: Path) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = cfg["width"], cfg["height"]
    paths: list[Path] = []

    for i, scene in enumerate(scenes):
        out_path = out_dir / f"scene_{i:02d}.jpg"
        keyword = " ".join(scene.get("keywords") or ["cinematic"])[:80]
        done = False

        for backend, key in (("pexels", cfg.pexels_key), ("pixabay", cfg.pixabay_key)):
            if done or not key:
                continue
            try:
                fn = _pexels if backend == "pexels" else _pixabay
                done = fn(keyword, out_path, width, height, key)
                if done:
                    print(f"[visuals] scene {i}: {backend} '{keyword}'")
            except Exception as exc:  # noqa: BLE001
                print(f"[visuals] scene {i}: {backend} failed ({exc})")

        if not done:
            top, bottom = PALETTE[i % len(PALETTE)]
            _gradient(width, height, top, bottom).save(out_path, quality=90)
            print(f"[visuals] scene {i}: generated background")

        paths.append(out_path)

    return paths
