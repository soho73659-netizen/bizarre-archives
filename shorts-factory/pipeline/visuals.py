"""Scene media for each cut.

Per cut, priority order:
  1. Pixabay VIDEO  (PIXABAY_API_KEY)  - real moving footage (looks "edited")
  2. Pexels photo   (PEXELS_API_KEY)   - real vertical photos
  3. Pixabay photo  (PIXABAY_API_KEY)
  4. Pillow gradient                    - zero keys, still animates via Ken-Burns

Media is de-duplicated across the whole video so you never see the same clip twice.
Images are normalised to the target 9:16 size; videos are passed through raw and
sized by ffmpeg during assembly.
"""
from __future__ import annotations

from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter

PALETTE = [
    ((12, 26, 46), (36, 12, 40)),
    ((10, 34, 40), (6, 14, 30)),
    ((40, 18, 12), (12, 10, 24)),
    ((18, 14, 44), (8, 30, 34)),
    ((30, 30, 34), (10, 12, 20)),
    ((44, 20, 30), (16, 10, 22)),
]

# suffixes appended to a search term so consecutive cuts look different
VARIETY = ["cinematic", "aerial", "close up", "dramatic", "slow motion", "documentary"]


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
    overlay = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(overlay)
    draw.ellipse((-width, height * 0.18, width * 2, height * 1.5), fill=225)
    overlay = overlay.filter(ImageFilter.GaussianBlur(width // 6))
    dark = Image.new("RGB", (width, height), (0, 0, 0))
    return Image.composite(img, dark, overlay)


def _download(url: str, out_path: Path) -> None:
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        with open(out_path, "wb") as fh:
            for chunk in r.iter_content(65536):
                fh.write(chunk)


def _pixabay_video(keyword: str, out_path: Path, key: str, used: set) -> bool:
    resp = requests.get(
        "https://pixabay.com/api/videos/",
        params={"key": key, "q": keyword, "per_page": 20, "safesearch": "true"},
        timeout=60,
    )
    resp.raise_for_status()
    for hit in resp.json().get("hits", []):
        vid = hit.get("id")
        if vid in used:
            continue
        clips = hit.get("videos", {})
        src = (clips.get("large") or clips.get("medium") or clips.get("small")
               or clips.get("tiny") or {}).get("url")
        if not src:
            continue
        try:
            _download(src, out_path)
            used.add(vid)
            return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _pexels_photo(keyword: str, out_path: Path, width: int, height: int,
                  key: str, used: set) -> bool:
    resp = requests.get(
        "https://api.pexels.com/v1/search",
        headers={"Authorization": key},
        params={"query": keyword, "orientation": "portrait", "per_page": 5},
        timeout=60,
    )
    resp.raise_for_status()
    for photo in resp.json().get("photos", []):
        pid = photo.get("id")
        if pid in used:
            continue
        src = photo["src"].get("large2x") or photo["src"].get("original")
        try:
            tmp = out_path.with_suffix(".src")
            _download(src, tmp)
            _fit(Image.open(tmp), width, height).save(out_path, quality=90)
            tmp.unlink(missing_ok=True)
            used.add(pid)
            return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _pixabay_photo(keyword: str, out_path: Path, width: int, height: int,
                   key: str, used: set) -> bool:
    resp = requests.get(
        "https://pixabay.com/api/",
        params={"key": key, "q": keyword, "image_type": "photo",
                "orientation": "vertical", "per_page": 5, "safesearch": "true"},
        timeout=60,
    )
    resp.raise_for_status()
    for hit in resp.json().get("hits", []):
        pid = hit.get("id")
        if pid in used:
            continue
        src = hit.get("largeImageURL") or hit.get("webformatURL")
        try:
            tmp = out_path.with_suffix(".src")
            _download(src, tmp)
            _fit(Image.open(tmp), width, height).save(out_path, quality=90)
            tmp.unlink(missing_ok=True)
            used.add(pid)
            return True
        except Exception:  # noqa: BLE001
            continue
    return False


def _keyword(kws: list[str], index: int) -> str:
    base = kws[index % len(kws)] if kws else "cinematic"
    return f"{base} {VARIETY[index % len(VARIETY)]}".strip()[:80]


def get_media_for_scene(cfg, scene: dict, count: int, out_dir: Path,
                        tag: str, used: set) -> list[dict]:
    """Return `count` distinct media items for a scene: [{path, kind}, ...]."""
    out_dir.mkdir(parents=True, exist_ok=True)
    width, height = cfg["width"], cfg["height"]
    kws = [str(k).strip() for k in (scene.get("keywords") or []) if str(k).strip()]

    media: list[dict] = []
    for j in range(count):
        stem = out_dir / f"{tag}_{j:02d}"
        keyword = _keyword(kws, j)
        got: dict | None = None

        if cfg.pixabay_key:
            p = stem.with_suffix(".mp4")
            if _pixabay_video(keyword, p, cfg.pixabay_key, used):
                got = {"path": p, "kind": "video"}
        if got is None and cfg.pexels_key:
            p = stem.with_suffix(".jpg")
            if _pexels_photo(keyword, p, width, height, cfg.pexels_key, used):
                got = {"path": p, "kind": "image"}
        if got is None and cfg.pixabay_key:
            p = stem.with_suffix(".jpg")
            if _pixabay_photo(keyword, p, width, height, cfg.pixabay_key, used):
                got = {"path": p, "kind": "image"}
        if got is None:
            p = stem.with_suffix(".jpg")
            top, bottom = PALETTE[(len(used) + j) % len(PALETTE)]
            _gradient(width, height, top, bottom).save(p, quality=90)
            got = {"path": p, "kind": "image"}

        print(f"[visuals] {tag} cut {j}: {got['kind']} '{keyword}'")
        media.append(got)

    return media
