"""
Bizarre Archives - single-file engine.

Merged, self-contained version of the core/* modules so the whole backend can be
deployed as one file (e.g. pasted straight into a GitHub repo).

Provides: config constants, Gemini script writing, topic rotation, free image
generation (Cloudflare FLUX / Pollinations), Edge-TTS voiceover, ASS captions,
procedural SFX + music bed, and the FFmpeg video assembler.
"""
import asyncio
import base64
import json
import os
import random
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path

import requests
import edge_tts


"""
Central configuration for the Bizarre Archives auto-agent.

All tunable knobs live here so nothing else needs editing.
Environment variables (set these in your Hugging Face Space "Settings -> Variables and secrets"):
  GEMINI_API_KEY  - your free Google AI Studio key (REQUIRED for script writing)
  GEMINI_MODEL    - optional, default gemini-3.5-flash-lite
  CAPTION_FONT    - optional, default "Noto Sans"
"""

# ---------------------------------------------------------------- paths
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
BGM_DIR = ASSETS_DIR / "bgm"
SFX_DIR = ASSETS_DIR / "sfx"
FONTS_DIR = ASSETS_DIR / "fonts"
OUTPUT_DIR = BASE_DIR / "outputs"
WORK_DIR = BASE_DIR / "work"
DATA_DIR = BASE_DIR / "data"
HISTORY_FILE = DATA_DIR / "history.json"

for _d in (BGM_DIR, SFX_DIR, FONTS_DIR, OUTPUT_DIR, WORK_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------- video specs
VIDEO_W = 1080
VIDEO_H = 1920
FPS = 30
XFADE_DUR = 0.5          # seconds of cross-transition between images
LOOP_BRIDGE = 0.6        # seconds of the opening image re-appended at the end (seamless loop)
MIN_SECONDS = 30
MAX_SECONDS = 45

# ---------------------------------------------------------------- audio levels (linear gain)
VOICE_VOLUME = 1.0
BGM_VOLUME = 0.28        # music clearly audible but still under the voice
SFX_VOLUME = 0.30
AUDIO_SR = 48000

# ---------------------------------------------------------------- captions
CAPTION_FONT = os.environ.get("CAPTION_FONT", "Noto Sans").strip()
CAPTION_CHUNK_WORDS = 3  # words per on-screen caption card
HIGHLIGHT_COLOR = "&H0033CCFF&"   # warm gold in ASS BGR (&HAABBGGRR): #FFCC33
BASE_COLOR = "&H00FFFFFF&"        # white

# Opening hook title card + closing brand sting (drawn as ASS overlays).
HOOK_TITLE_SIZE = 104
END_CARD_SIZE = 46
END_CARD_TEXT = "BIZARRE ARCHIVES"

# A single locked "film recipe" appended to every generated image prompt so all
# 10-12 stills share ONE look (lighting, palette, grain) instead of drifting into
# different films frame-to-frame. Text/watermark are suppressed to avoid AI gibberish.
IMAGE_STYLE_SUFFIX = (
    "35mm documentary film still, natural available light, shallow depth of field, "
    "muted teal-and-amber colour grade, subtle film grain, cohesive cinematic look, "
    "no text, no watermark, no logo"
)

# ---------------------------------------------------------------- script / LLM
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "").strip()
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()

# ---------------------------------------------------------------- network
# Only used when running behind a proxy (e.g. a sandbox). Empty on Hugging Face Spaces.
PROXY = (os.environ.get("HTTPS_PROXY") or os.environ.get("https_proxy") or "").strip() or None
PROXIES = {"http": PROXY, "https": PROXY} if PROXY else None


"""Minimal Google Gemini REST client (free tier friendly). Returns parsed JSON."""



class LLMError(RuntimeError):
    pass


def _extract_json(text: str) -> dict:
    text = text.strip()
    # strip markdown fences if present
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # fall back to first {...} block
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return json.loads(text[start:end + 1])
    raise LLMError("Could not parse JSON from model response")


# Google retires model names over time and new accounts only get the newest ones.
# Instead of trusting a hardcoded list, we ASK the API which models this key can use
# (ListModels) and prefer the newest flash / flash-lite text models. The static list
# below is only a last-resort guess if the discovery call itself fails.
GEMINI_FALLBACK_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.5-flash",
    "gemini-2.5-flash",
]
_working_model = None
_available_models = None

# single-purpose model families that are never used for writing the script text
_SPECIAL_MODELS = (
    "tts", "image", "transcribe", "embedding", "aqa", "robotics", "computer-use",
    "deep-research", "lyria", "nano-banana", "antigravity", "veo", "vision",
)


def _discover_models(api_key: str):
    """Return the model names this key can call for generateContent, best-first."""
    global _available_models
    if _available_models is not None:
        return _available_models
    names = []
    try:
        r = requests.get("https://generativelanguage.googleapis.com/v1beta/models",
                         params={"key": api_key}, timeout=30, proxies=PROXIES)
        if r.status_code == 200:
            for m in r.json().get("models", []):
                if "generateContent" not in (m.get("supportedGenerationMethods") or []):
                    continue
                n = (m.get("name", "") or "").split("/")[-1]
                if n and "embedding" not in n and "aqa" not in n:
                    names.append(n)
    except Exception:
        pass

    def rank(n):
        # General text models first ("-latest" aliases and plain flash/flash-lite),
        # single-purpose models (image / tts / transcribe / etc.) only as a last resort.
        if any(s in n for s in _SPECIAL_MODELS):
            return (1, n)
        if n.endswith("-latest") or "flash-lite" in n:
            return (0, "0" + n)
        if "flash" in n:
            return (0, "1" + n)
        if "pro" in n:
            return (0, "2" + n)
        return (0, "3" + n)

    names.sort(key=rank)
    _available_models = names
    return names


def _model_chain(model: str, api_key: str = None):
    """Requested model first, then live-discovered models, then the static fallback list."""
    chain = []

    def add(m):
        if m and m not in chain:
            chain.append(m)

    add(_working_model)
    add(model)
    if api_key:
        for m in _discover_models(api_key):
            add(m)
    for m in GEMINI_FALLBACK_MODELS:
        add(m)
    return chain


def gemini_generate_json(system: str, user: str, api_key: str, model: str,
                         temperature: float = 1.15, timeout: int = 180) -> dict:
    global _working_model
    if not api_key:
        raise LLMError("Missing GEMINI_API_KEY. Add it in Space settings as a secret.")
    body = {
        "system_instruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {
            "temperature": temperature,
            "topP": 0.95,
            "responseMimeType": "application/json",
        },
    }
    last_err = None
    for m in _model_chain(model, api_key):
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{m}:generateContent"
        r = requests.post(url, params={"key": api_key}, json=body,
                          timeout=timeout, proxies=PROXIES)
        if r.status_code == 200:
            try:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
            except (KeyError, IndexError):
                raise LLMError(f"Unexpected Gemini response: {r.text[:400]}")
            _working_model = m          # remember what worked for the next call
            return _extract_json(text)
        # model retired / not enabled for this account / rate-limited / transient overload
        # -> briefly back off and try the next known model name
        if r.status_code in (400, 404, 429) or r.status_code >= 500:
            last_err = LLMError(f"Gemini error {r.status_code} (model {m}): {r.text[:300]}")
            if r.status_code == 429 or r.status_code >= 500:
                time.sleep(0.8)
            continue
        raise LLMError(f"Gemini error {r.status_code}: {r.text[:400]}")
    raise last_err or LLMError("Gemini request failed for all known models")


"""
Topic-rotation engine.

Guarantees variety: every episode rotates sub-genre, era and NARRATOR PERSONA
(voice + delivery) using a persistent history log so we never repeat the same
flavour twice in a row, and feed the recent list to the LLM so topics stay fresh.
"""


# ---------------------------------------------------------------- sub-genres (rotated)
GENRES = [
    {"name": "Forgotten Military & War Experiments",
     "examples": ["1856 US Army Camel Corps", "WWII bat bombs", "pigeon-guided missiles",
                  "Project Iceworm", "acoustic listening mirrors", "war dogs of the Pacific"]},
    {"name": "Unsolved Cold Cases & Historical Mysteries",
     "examples": ["D.B. Cooper", "the Somerton Man", "the Tamam Shud cipher",
                  "the Mary Celeste", "the Lead Masks case", "the Dyatlov Pass incident"]},
    {"name": "Weird Science, Medicine & Engineering Blunders",
     "examples": ["the Tacoma Narrows collapse", "radium girls", "lobotomy craze",
                  "Piltdown Man hoax", "the Great Molasses Flood" ]},
    {"name": "Strange Disasters & Freak Natural Events",
     "examples": ["the 1816 Year Without a Summer", "the Tunguska event",
                  "the London Beer Flood", "the Halifax Explosion"]},
    {"name": "Eccentric Historical Figures & Bizarre Laws",
     "examples": ["the man who lived on a pole for years", "Tarrare the eater",
                  "a medieval trial of animals", "an outlaw queen", "a self-made emperor"]},
    {"name": "Lost Ships, Buried Treasure & Sunken Secrets",
     "examples": ["the Antikythera mechanism", "Spanish galleon gold",
                  "the San José wreck", "a buried outlaw cache"]},
    {"name": "Spies, Codes & Cold War Secrets",
     "examples": ["a hollow nickel cipher", "a defector who vanished",
                  "a Soviet listening bug in a US embassy", "one-time pad mysteries"]},
]

# ---------------------------------------------------------------- narrator personas (rotated)
# Each persona pins a distinct Microsoft Edge neural voice + delivery, so tone changes every time.
PERSONAS = [
    {"name": "Tense True-Crime Investigator", "voice": "en-US-GuyNeural", "rate": "-3%", "pitch": "-3Hz"},
    {"name": "Late-Night Mystery Narrator", "voice": "en-US-AndrewMultilingualNeural", "rate": "-6%", "pitch": "-4Hz"},
    {"name": "Dry-Witted Frontier Chronicler", "voice": "en-US-ChristopherNeural", "rate": "-2%", "pitch": "-6Hz"},
    {"name": "Brisk Archival Reporter", "voice": "en-US-EricNeural", "rate": "+4%", "pitch": "+0Hz"},
    {"name": "Veteran Newsreel Anchor", "voice": "en-US-AndrewNeural", "rate": "-2%", "pitch": "-2Hz"},
    {"name": "Gravelly Old-Salt Sea Captain", "voice": "en-US-RogerNeural", "rate": "-4%", "pitch": "-8Hz"},
    {"name": "Urgent Cold-War Broadcaster", "voice": "en-US-BrianNeural", "rate": "+3%", "pitch": "-1Hz"},
    {"name": "Calm Forensic Analyst", "voice": "en-US-JennyNeural", "rate": "+0%", "pitch": "-2Hz"},
    {"name": "Raspy Noir Detective", "voice": "en-US-SteffanNeural", "rate": "-3%", "pitch": "-5Hz"},
    {"name": "Warm Down-Home Storyteller", "voice": "en-US-BrianMultilingualNeural", "rate": "-2%", "pitch": "-3Hz"},
    {"name": "Sharp Investigative Female Lead", "voice": "en-US-AvaMultilingualNeural", "rate": "+2%", "pitch": "+0Hz"},
    {"name": "Measured Female Doc Historian", "voice": "en-US-AriaNeural", "rate": "-2%", "pitch": "-2Hz"},
]

VOICES = sorted({p["voice"] for p in PERSONAS})


def _load() -> dict:
    if HISTORY_FILE.exists():
        try:
            return json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"episodes": []}


def _save(data: dict) -> None:
    HISTORY_FILE.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def recent(n: int = 15) -> dict:
    return _load().get("episodes", [])[-n:]


def recent_topics_text(n: int = 15) -> str:
    eps = recent(n)
    if not eps:
        return "(none yet - this is the first episode)"
    return "\n".join(f"- {e.get('genre','?')}: {e.get('topic','?')} [{e.get('persona','?')}]" for e in eps)


def recent_genres() -> list:
    return [e.get("genre") for e in recent(6) if e.get("genre")]


def recent_personas() -> list:
    return [e.get("persona") for e in recent(5) if e.get("persona")]


def pick_rotation() -> dict:
    """Pick the least-recently-used genre + persona for maximum variety."""
    used_g = recent_genres()
    used_p = recent_personas()
    genre_pool = [g for g in GENRES if g["name"] not in used_g] or GENRES
    persona_pool = [p for p in PERSONAS if p["name"] not in used_p] or PERSONAS
    return {"genre": random.choice(genre_pool), "persona": random.choice(persona_pool)}


def persona_by_name(name: str):
    for p in PERSONAS:
        if p["name"] == name:
            return p
    return None


def record(topic: str, genre: str, persona: str) -> None:
    data = _load()
    data.setdefault("episodes", []).append({
        "topic": topic, "genre": genre, "persona": persona,
        "ts": int(time.time()),
    })
    _save(data)


def list_episodes() -> list:
    """Every recorded episode, oldest first."""
    return _load().get("episodes", [])


def delete_episode(index: int) -> None:
    """Delete one episode (by its position in the full list) from the no-repeat memory."""
    data = _load()
    eps = data.get("episodes", [])
    if 0 <= index < len(eps):
        eps.pop(index)
        data["episodes"] = eps
        _save(data)


"""
Image generation - pluggable, free, vertical.

Backends (auto-picked, or force with env IMAGE_BACKEND):
  "cloudflare"   - FREE, best quality. Cloudflare Workers AI hosts FLUX.1-schnell with a
                   recurring free allowance (10,000 neurons/day ~ 170 images, resets daily).
                   Used automatically when CLOUDFLARE_ACCOUNT_ID + CLOUDFLARE_API_TOKEN are set.
  "pollinations" - FREE, no key, no signup (zero-setup fallback). One model (Sana),
                   rate-limited to ~1 image / 45s per IP. Always works with nothing configured.
  "huggingface"  - needs PAID HF credits now (not free); kept only for completeness.

Optional envs:
  CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN - enable the free FLUX backend (recommended).
  CLOUDFLARE_MODEL   - default "@cf/black-forest-labs/flux-1-schnell".
                       Use "@cf/stabilityai/stable-diffusion-xl-base-1.0" for native 9:16.
  CLOUDFLARE_STEPS   - default 4 (flux) / 20 (sdxl).
  POLLINATIONS_TOKEN - optional token for higher keyless limits.
"""



POLL_TOKEN = os.environ.get("POLLINATIONS_TOKEN", "").strip()
POLL_REFERRER = os.environ.get("POLLINATIONS_REFERRER", "bizarrearchives").strip()
HF_TOKEN = os.environ.get("HF_TOKEN", "").strip()
HF_IMAGE_MODEL = os.environ.get("HF_IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell").strip()
CF_ACCOUNT = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "").strip()
CF_TOKEN = os.environ.get("CLOUDFLARE_API_TOKEN", "").strip()
CF_MODEL = os.environ.get("CLOUDFLARE_MODEL", "@cf/black-forest-labs/flux-1-schnell").strip()
try:
    CF_STEPS = int(os.environ.get("CLOUDFLARE_STEPS", "0") or 0)
except ValueError:
    CF_STEPS = 0

_env_backend = os.environ.get("IMAGE_BACKEND", "").strip().lower()
if _env_backend:
    BACKEND = _env_backend
elif CF_ACCOUNT and CF_TOKEN:
    BACKEND = "cloudflare"
else:
    BACKEND = "pollinations"

# Free classic API caps at 576x1024 (9:16). Ask for that to keep calls light.
_POLL_W = min(VIDEO_W, 576)
_POLL_H = min(VIDEO_H, 1024)
_POLL = "https://image.pollinations.ai/prompt/{prompt}"

# Global pacer: the keyless tier allows ~1 image / 45s per IP. We learn the real
# window from the server's "Retry after Ns" and never fire before it's up.
_RETRY_DEFAULT = 46
_GAP_BETWEEN = 23          # try ~2 per window (works better with a referrer)
_KEEPOUT_UNTIL = 0.0
_PACE_LOCK = threading.Lock()


def _ok(content: bytes) -> bool:
    return len(content) > 8000


def _pace_wait():
    with _PACE_LOCK:
        delay = _KEEPOUT_UNTIL - time.time()
    if delay > 0:
        time.sleep(delay)


def _pace_hold(seconds: float):
    global _KEEPOUT_UNTIL
    with _PACE_LOCK:
        _KEEPOUT_UNTIL = max(_KEEPOUT_UNTIL, time.time() + max(0.0, seconds))


def _retry_after(text: str) -> int:
    m = re.search(r"[Rr]etry after (\d+)", text or "")
    return int(m.group(1)) + 3 if m else _RETRY_DEFAULT


def _gen_pollinations(prompt, seed, model, timeout):
    """Returns (jpeg_bytes, None) on success or (None, wait_seconds) when limited."""
    url = _POLL.format(prompt=urllib.parse.quote(prompt, safe=""))
    params = {"width": _POLL_W, "height": _POLL_H, "nologo": "true",
              "model": model, "seed": seed, "safe": "false"}
    if POLL_REFERRER:
        params["referrer"] = POLL_REFERRER
    if POLL_TOKEN:
        params["token"] = POLL_TOKEN
    r = requests.get(url, params=params, timeout=timeout, proxies=PROXIES)
    if r.status_code == 200 and _ok(r.content):
        return r.content, None
    # 402 / 429 -> read the server's own retry hint (unauthenticated tier is per-IP)
    body = ""
    try:
        body = json.dumps(r.json())
    except Exception:
        body = r.text or ""
    return None, _retry_after(body)


def _gen_huggingface(prompt, seed, timeout):
    if not HF_TOKEN:
        raise RuntimeError("HF_TOKEN not set (needed for IMAGE_BACKEND=huggingface).")
    url = f"https://router.huggingface.co/hf-inference/models/{HF_IMAGE_MODEL}"
    headers = {"Authorization": f"Bearer {HF_TOKEN}", "Accept": "image/jpeg"}
    payload = {"inputs": prompt,
               "parameters": {"width": VIDEO_W, "height": VIDEO_H, "seed": seed}}
    r = requests.post(url, headers=headers, json=payload, timeout=timeout, proxies=PROXIES)
    if r.status_code == 200 and len(r.content) > 8000:
        return r.content
    raise RuntimeError(f"HF image error {r.status_code}: {r.text[:200]}")


def _gen_cloudflare(prompt, seed, timeout):
    """Cloudflare Workers AI (free daily allowance). Returns JPEG/PNG bytes.

    The endpoint may return EITHER raw bytes (content-type image/* or
    application/octet-stream) OR JSON {"result": {"image": "<base64>"}}, depending
    on the model - so accept both, plus a data-URI base64 prefix."""
    if not (CF_ACCOUNT and CF_TOKEN):
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID / CLOUDFLARE_API_TOKEN not set.")
    url = f"https://api.cloudflare.com/client/v4/accounts/{CF_ACCOUNT}/ai/run/{CF_MODEL}"
    headers = {"Authorization": f"Bearer {CF_TOKEN}"}
    if "flux" in CF_MODEL:
        # flux-1-schnell only accepts {prompt, steps}; sending "seed" makes the API
        # reject the call with HTTP 400 "Additional or unevaluated properties '/seed'".
        payload = {"prompt": prompt, "steps": CF_STEPS or 4}
    else:  # SDXL family: native portrait + configurable steps
        payload = {"prompt": prompt, "seed": seed,
                   "width": 768, "height": 1344, "num_steps": CF_STEPS or 20}
    r = requests.post(url, headers=headers, json=payload, timeout=timeout, proxies=PROXIES)

    if r.status_code in (401, 403):
        raise RuntimeError(f"Cloudflare auth failed ({r.status_code}). Check your token. {r.text[:200]}")
    if r.status_code == 429:
        return None, _RETRY_DEFAULT
    if r.status_code == 200:
        ctype = (r.headers.get("content-type") or "").lower()
        if ctype.startswith("image") or ctype.startswith("application/octet-stream"):
            if _ok(r.content):
                return r.content, None
        # JSON body -> base64 image under result.image (strip any data: prefix)
        try:
            data = r.json()
        except Exception:
            data = None
        if isinstance(data, dict):
            img = (data.get("result") or {}).get("image")
            if img:
                if isinstance(img, str) and img.lstrip().startswith("data:"):
                    img = img.split(",", 1)[-1]
                try:
                    blob = base64.b64decode(img)
                    if _ok(blob):
                        return blob, None
                except Exception:
                    pass
        if _ok(r.content):            # not JSON but still a real image
            return r.content, None
    raise RuntimeError(f"Cloudflare image error {r.status_code}: {r.text[:200]}")


def generate_image(prompt: str, out_path, seed=None, model="flux",
                   timeout=180, retries=5) -> str:
    """Generate one image, falling back to the keyless backend if the primary
    service fails - so a render never dies on one flaky provider."""
    out_path = Path(out_path)
    seed = seed if seed is not None else random.randint(1, 2_000_000_000)
    order = [BACKEND] + ([] if BACKEND == "pollinations" else ["pollinations"])
    last_err = None
    for backend in order:
        # Cloudflare is fast when healthy; cap its retries so a broken call can't
        # burn ~15 minutes on backoff before we move on to the fallback backend.
        tries = min(retries, 2) if backend == "cloudflare" else retries
        for attempt in range(tries):
            try:
                if backend == "cloudflare":
                    content, wait = _gen_cloudflare(prompt, seed, timeout)
                elif backend == "huggingface":
                    content, wait = _gen_huggingface(prompt, seed, timeout), None
                else:
                    _pace_wait()                   # never fire before the window opens
                    content, wait = _gen_pollinations(prompt, seed, model, timeout)
                if content:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    out_path.write_bytes(content)
                    if backend == "pollinations":
                        _pace_hold(_GAP_BETWEEN)
                    return str(out_path)
                last_err = "rate-limited"
                if wait:
                    _pace_hold(wait)               # honour the server's own cooldown
            except Exception as e:  # noqa: BLE001
                last_err = str(e)
                if "auth" in last_err.lower() or "not set" in last_err.lower():
                    break                          # bad credentials: jump to the fallback backend
                time.sleep(2 + attempt * 3)
    raise RuntimeError(f"Image failed for '{prompt[:60]}...': {last_err}")


def probe_backend(timeout=60):
    """Try the ACTIVE primary backend once with a tiny prompt, so a bad key/config can be
    caught in seconds instead of after a full render. Returns (ok: bool, detail: str)."""
    prompt = "Photorealistic close-up of a vintage brass pocket watch on weathered wood, 50mm"
    try:
        if BACKEND == "cloudflare":
            content, wait = _gen_cloudflare(prompt, 1, timeout)
        elif BACKEND == "huggingface":
            content, wait = _gen_huggingface(prompt, 1, timeout), None
        else:
            content, wait = _gen_pollinations(prompt, 1, "flux", timeout)
        if content:
            return True, f"{BACKEND} is working ({len(content):,} bytes returned)."
        return False, f"{BACKEND} returned no image (likely rate-limited; retry in ~{wait}s)."
    except Exception as e:  # noqa: BLE001
        return False, f"{BACKEND} failed: {e}"


def generate_all(prompts, out_dir, model="flux", max_workers=1, log=print) -> list:
    """Sequential by default to respect the free-tier per-IP window. Order preserved.
    If one image can't be produced it is backfilled with a neighbour so the
    episode still renders (never fail the whole video)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = [None] * len(prompts)

    for i, prompt in enumerate(prompts):
        path = out_dir / f"image_{i + 1:02d}.jpg"
        # append the locked film recipe to every prompt so all frames share one look
        full_prompt = f"{prompt.strip().rstrip('.')}. {IMAGE_STYLE_SUFFIX}"
        try:
            generate_image(full_prompt, path, model=model)
            results[i] = str(path)
            log(f"    image {i + 1}/{len(prompts)} ready")
        except Exception as e:  # noqa: BLE001
            log(f"    image {i + 1}/{len(prompts)} FAILED ({e}) - will reuse a neighbour")

    # graceful degradation: fill any gaps with the closest successful image
    good = [p for p in results if p]
    if not good:
        raise RuntimeError("No images could be generated - image service is down.")
    for i, r in enumerate(results):
        if r is None:
            donor = None
            for off in range(1, len(results)):
                for cand in (i - off, i + off):
                    if 0 <= cand < len(results) and results[cand]:
                        donor = results[cand]
                        break
                if donor:
                    break
            donor = donor or good[0]
            alt = out_dir / f"image_{i + 1:02d}.jpg"
            alt.write_bytes(Path(donor).read_bytes())
            results[i] = str(alt)
    return results


"""Voiceover via Microsoft Edge TTS (free, no key). Returns mp3 + word-level timings."""




async def _synth(text, voice, rate, pitch, volume, out_mp3):
    communicate = edge_tts.Communicate(
        text, voice, rate=rate, pitch=pitch, volume=volume,
        boundary="WordBoundary", proxy=PROXY,
    )
    words = []
    with open(out_mp3, "wb") as f:
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                f.write(chunk["data"])
            elif chunk["type"] == "WordBoundary":
                words.append({
                    "start": round(chunk["offset"] / 1e7, 3),
                    "dur": round(chunk["duration"] / 1e7, 3),
                    "word": chunk["text"],
                })
    return words


def _rate_pct(rate) -> int:
    """Parse an Edge-TTS rate like '+0%' / '-10%' into an int number of percent."""
    try:
        return int(str(rate).strip().replace("%", "").replace("+", "") or 0)
    except ValueError:
        return 0


def synthesize(text: str, voice: str, out_mp3, rate="+0%", pitch="+0Hz", volume="+0%",
               max_seconds=None):
    """Blocking wrapper. Returns (mp3_path, words).

    If ``max_seconds`` is given and the narration runs long, the voice is re-synthesized
    slightly faster so the FINAL VIDEO stays under the length cap (word timings are
    re-derived from the faster take so captions stay in sync)."""
    out_mp3 = str(out_mp3)
    words = asyncio.run(_synth(text, voice, rate, pitch, volume, out_mp3))
    if not Path(out_mp3).exists() or Path(out_mp3).stat().st_size < 1000:
        raise RuntimeError("Edge TTS produced no audio (check connectivity / voice name).")
    if max_seconds:
        dur = probe_duration(out_mp3)
        if dur > max_seconds:
            base = _rate_pct(rate)
            want = (1 + base / 100.0) * dur / max_seconds
            pct = min(int(round((want - 1) * 100)), base + 40)   # never speed up > +40% over base
            if pct > base:
                words = asyncio.run(_synth(text, voice, f"{pct:+d}%", pitch, volume, out_mp3))
    return out_mp3, words


"""Build a styled ASS subtitle file from Edge-TTS word timings.

- Chunks words into short on-screen cards (Short/Reels style), wrapping long lines.
- Color-pops dates, numbers and key names listed in `highlights`.
- 100% zero emojis.
"""


_ALNUM = re.compile(r"[^a-z0-9]+")
MAX_CHARS = 24          # keep caption cards narrow so nothing clips off-screen
FONT_SIZE = 80
# Distance (px) from the BOTTOM of the 1080x1920 frame to the caption block. Larger = higher.
# 480 puts captions in the lower-third safe zone, clearly below the vertical middle and above
# the YouTube Shorts / Reels bottom UI (channel name + buttons).
CAPTION_MARGIN_V = 480


def _norm(s: str) -> str:
    """lowercase + drop everything that isn't a letter/number (spaces included)."""
    return _ALNUM.sub("", s.lower())


def _fmt(t: float) -> str:
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{s:05.2f}"


def _chunk_words(words):
    chunks, cur = [], []
    for i, w in enumerate(words):
        cur.append(w)
        joined = " ".join(x["word"] for x in cur)
        end_here = (len(cur) >= CAPTION_CHUNK_WORDS or len(joined) >= MAX_CHARS
                    or re.search(r"[.!?]$", w["word"].strip()) is not None)
        if i + 1 < len(words):
            gap = words[i + 1]["start"] - (w["start"] + w["dur"])
            if gap > 0.5:
                end_here = True
        if end_here:
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    return chunks


def _mark_highlights(chunk, highlight_keys):
    """Robustly flag tokens that overlap any highlight phrase (handles multi-word tokens)."""
    tokens = [w["word"] for w in chunk]
    norms = [_norm(t) for t in tokens]
    concat, spans = "", []
    for n in norms:
        spans.append((len(concat), len(concat) + len(n)))
        concat += n
    flags = [False] * len(tokens)
    for key in highlight_keys:
        if not key:
            continue
        start = 0
        while True:
            idx = concat.find(key, start)
            if idx == -1:
                break
            end = idx + len(key)
            for i, (s, e) in enumerate(spans):
                if s < end and e > idx:
                    flags[i] = True
            start = idx + 1
    # always pop numbers / dates (auto-highlight any token containing a digit)
    for i, t in enumerate(tokens):
        if re.search(r"\d", t):
            flags[i] = True
    return flags


def _title_card(text) -> str:
    """Shorten a topic into a punchy on-screen opening title (<= ~42 chars, upper-case)."""
    t = re.sub(r"\s+", " ", str(text or "")).strip().rstrip(".!?")
    if not t:
        return ""
    if len(t) > 42:
        kept = ""
        for w in t.split():
            if kept and len(kept) + len(w) + 1 > 42:
                break
            kept = (kept + " " + w).strip()
        t = kept or t[:42]
    return t.upper()


def build_ass(words, highlights, out_path, duration=None,
              hook_text=None, hook_end=None, end_text=None,
              end_start=None, end_stop=None) -> str:
    out_path = str(out_path)
    highlight_keys = []
    for h in highlights or []:
        k = _norm(str(h))
        if k:
            highlight_keys.append(k)

    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {VIDEO_W}
PlayResY: {VIDEO_H}
WrapStyle: 0
ScaledBorderAndShadow: yes
YCbCr Matrix: TV.709

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Base,{CAPTION_FONT},{FONT_SIZE},{BASE_COLOR},&H000000FF,&H00101010,&H78000000,-1,0,0,0,100,100,0,0,1,6,3,2,110,110,{CAPTION_MARGIN_V},1
Style: Title,{CAPTION_FONT},{HOOK_TITLE_SIZE},{HIGHLIGHT_COLOR},&H000000FF,&H00101010,&H78000000,-1,0,0,0,100,100,2,0,1,8,5,8,90,90,300,1
Style: Card,{CAPTION_FONT},{END_CARD_SIZE},{HIGHLIGHT_COLOR},&H000000FF,&H00101010,&H78000000,-1,0,0,0,100,100,4,0,1,4,2,2,90,90,130,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    lines = []
    for chunk in _chunk_words(words):
        flags = _mark_highlights(chunk, highlight_keys)
        # Word-pop ("karaoke") style: keep the whole card on screen but emit one event
        # per word so the word being spoken pops to the highlight colour and grows a
        # little - far more engaging than a static card. Every word of the card is drawn
        # in each event, with the active one styled.
        for i, w in enumerate(chunk):
            start = w["start"]
            end = chunk[i + 1]["start"] if i + 1 < len(chunk) else w["start"] + w["dur"]
            if end - start < 0.04:
                end = start + 0.04
            pieces = []
            for j, (ww, hl) in enumerate(zip(chunk, flags)):
                txt = ww["word"].replace("\\", "").replace("{", "").replace("}", "")
                if j == i:                      # the word being spoken right now
                    pieces.append(f"{{\\c{HIGHLIGHT_COLOR}\\fscx115\\fscy115}}{txt}{{\\r}}")
                elif hl:
                    pieces.append(f"{{\\c{HIGHLIGHT_COLOR}}}{txt}{{\\c{BASE_COLOR}}}")
                else:
                    pieces.append(txt)
            text = " ".join(pieces)
            lines.append(f"Dialogue: 0,{_fmt(start)},{_fmt(end)},Base,,0,0,0,,{text}")

    def _esc(t):
        return str(t or "").replace("\\", "").replace("{", "").replace("}", "").strip()

    # Opening hook title (gold, top of frame) - holds while the first lines are spoken.
    if hook_text:
        he = float(hook_end) if hook_end is not None else 2.4
        if he > 0.25:
            lines.append(
                f"Dialogue: 1,{_fmt(0.05)},{_fmt(he)},Title,,0,0,0,,"
                f"{{\\fad(180,350)}}{_esc(hook_text)}")

    # Closing brand sting (small, bottom) - fades in near the end, out before the loop.
    if end_text and end_start is not None:
        es = float(end_stop) if end_stop is not None else end_start + 2.0
        if es > float(end_start) + 0.25:
            lines.append(
                f"Dialogue: 1,{_fmt(end_start)},{_fmt(es)},Card,,0,0,0,,"
                f"{{\\fad(300,400)}}{_esc(end_text)}")

    Path(out_path).write_text(header + "\n".join(lines) + "\n", encoding="utf-8")
    return out_path


"""Procedural, licence-free SFX + ambient music bed generated with FFmpeg.

Drop your own royalty-free files into assets/bgm/ or assets/sfx/ to override the defaults.
The defaults are generated once and reused.
"""



def _run_quiet(cmd):
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _make_sfx(path: Path, filter_expr: str, lavfi_inputs):
    if path.exists() and path.stat().st_size > 1000:
        return
    cmd = ["ffmpeg", "-y"]
    for src in lavfi_inputs:
        cmd += ["-f", "lavfi", "-i", src]
    cmd += ["-filter_complex", filter_expr, "-map", "[o]",
            "-ar", str(AUDIO_SR), str(path)]
    _run_quiet(cmd)


def _make_bed(path: Path):
    if path.exists() and path.stat().st_size > 10000:
        return
    dur = 45
    # Audible ambient pad (A-minor-ish) in the range a phone speaker can actually play.
    # The previous 55/82/110 Hz drone was mostly below what small speakers reproduce,
    # which is why the music sounded missing. Slow tremolo + a touch of echo add movement.
    tones = [220.0, 261.63, 329.63, 440.0]          # A3 C4 E4 A4
    cmd = ["ffmpeg", "-y"]
    for f in tones:
        cmd += ["-f", "lavfi", "-i", f"sine=f={f}:d={dur}"]
    cmd += ["-f", "lavfi", "-i", f"anoisesrc=d={dur}:c=brown:a=0.05"]
    cmd += ["-filter_complex",
            "[0][1][2][3][4]amix=inputs=5:normalize=0,volume=0.20,"
            "tremolo=f=0.15:d=0.40,"
            "aecho=0.8:0.9:400|700:0.4|0.3,"
            f"afade=t=in:st=0:d=2,afade=t=out:st={dur - 2}:d=2[o]",
            "-map", "[o]", "-ar", str(AUDIO_SR), str(path)]
    _run_quiet(cmd)


def ensure_assets() -> None:
    """Create the default SFX + music bed if the folders are empty."""
    _make_sfx(SFX_DIR / "whoosh.wav",
              "[0]highpass=f=200,lowpass=f=9000,volume=1.8,"
              "afade=t=in:st=0:d=0.14,afade=t=out:st=0.40:d=0.32[o]",
              ["anoisesrc=d=0.8:c=pink:a=0.8"])
    _make_sfx(SFX_DIR / "thud.wav",
              "[0][1][2]amix=inputs=3:normalize=0,volume=1.2,"
              "afade=t=out:st=0.05:d=0.5[o]",
              ["sine=f=60:d=0.55", "sine=f=120:d=0.45", "anoisesrc=d=0.06:c=white:a=0.4"])
    _make_sfx(SFX_DIR / "riser.wav",
              "[0]highpass=f=350,lowpass=f=10000,volume=1.4,"
              "afade=t=in:st=0:d=1.2,afade=t=out:st=1.25:d=0.1[o]",
              ["anoisesrc=d=1.35:c=white:a=0.6"])
    _make_sfx(SFX_DIR / "paper.wav",
              "[0]highpass=f=1200,lowpass=f=6500,volume=1.3,"
              "afade=t=in:st=0:d=0.04,afade=t=out:st=0.28:d=0.22[o]",
              ["anoisesrc=d=0.5:c=pink:a=0.6"])
    _make_bed(BGM_DIR / "_default_bed.wav")


def pick_bgm(path=None) -> str:
    """Return the BGM file to use. `path` (e.g. a user-uploaded stock track) wins if valid,
    otherwise rotate randomly through whatever real tracks live in assets/bgm/, else the
    generated default bed."""
    if path and Path(path).exists():
        return str(path)
    ensure_assets()
    files = [p for p in BGM_DIR.glob("*.wav")] + [p for p in BGM_DIR.glob("*.mp3")]
    files = [p for p in files if p.stat().st_size > 10000]
    if not files:
        return str(BGM_DIR / "_default_bed.wav")
    return str(random.choice(files))


def sfx_path(name: str, overrides=None) -> str:
    """Return the file for an SFX slot ("whoosh"/"thud"/"riser"/"paper").
    `overrides` maps slot -> file path (user-uploaded stock SFX); it wins if valid."""
    if overrides and overrides.get(name) and Path(overrides[name]).exists():
        return str(overrides[name])
    p = SFX_DIR / f"{name}.wav"
    return str(p) if p.exists() else ""


"""
Video assembler (FFmpeg only - no heavy deps).

Produces a 1080x1920 MP4 from:
  - ordered AI images  -> Ken-Burns motion clips (varied per shot)
  - xfade transitions  -> varied per episode
  - ASS captions       -> burned in (highlighted dates/numbers, zero emoji)
  - voiceover + BGM + layered SFX -> mixed with the voice kept dominant
  - loop bridge        -> first image re-appended at the end for a seamless replay
"""


# A small, tasteful set of cross-transitions only. Randomly mixing in wipes, circles
# and pixelize reads as amateur/"slideshow"; consistent fades and soft slides look like
# one continuous film.
TRANSITIONS = ["fade", "dissolve", "smoothleft", "smoothright"]


def _run(cmd, cwd=None):
    cmd = list(map(str, cmd))
    if cmd and cmd[0] == "ffmpeg" and "-nostdin" not in cmd:
        cmd.insert(1, "-nostdin")          # never block on stdin (headless hosts)
    proc = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = proc.stdout.decode("utf-8", "ignore")[-1500:]
        raise RuntimeError(f"ffmpeg failed:\n{' '.join(cmd)}\n---\n{tail}")


def probe_duration(path) -> float:
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=nk=1:nw=1", str(path)])
    return float(out.decode().strip())


# ---------------------------------------------------------------- motion clip
def render_motion_clip(img, dur, idx, out, opener=False):
    frames = max(2, round(dur * FPS))
    # oversample 1.5x is plenty of headroom for the 1.30x max zoom while using far
    # less memory than a 2x (4K) intermediate - keeps the encode light on 1 GB hosts.
    W2, H2 = VIDEO_W * 3 // 2, VIDEO_H * 3 // 2
    cx = "iw/2-(iw/zoom/2)"
    cy = "ih/2-(ih/zoom/2)"
    if opener:
        # "Pattern interrupt": snap from a tighter crop back to normal in the first
        # ~0.4s, then settle into a slow push-in - grabs the eye in the first beat.
        pf = min(12, max(3, frames // 5))
        z = (f"if(lt(on,{pf}),1.32-0.32*(on/{pf}),"
             f"1.0+0.30*((on-{pf})/{max(frames - pf, 1)}))")
        x, y = cx, cy
    else:
        effect = idx % 6
        denom = max(frames - 1, 1)
        if effect == 0:      # slow zoom in
            z, x, y = f"1.0+0.30*(on/{frames})", cx, cy
        elif effect == 1:    # slow zoom out
            z, x, y = f"1.30-0.30*(on/{frames})", cx, cy
        elif effect == 2:    # pan right
            z, x, y = "1.18", f"(iw-iw/zoom)*(on/{denom})", cy
        elif effect == 3:    # pan left
            z, x, y = "1.18", f"(iw-iw/zoom)*(1-on/{denom})", cy
        elif effect == 4:    # tilt up
            z, x, y = "1.18", cx, f"(ih-ih/zoom)*(1-on/{denom})"
        else:                # tilt down
            z, x, y = "1.18", cx, f"(ih-ih/zoom)*(on/{denom})"

    vf = (f"scale={W2}:{H2}:force_original_aspect_ratio=increase:flags=lanczos,"
          f"crop={W2}:{H2},"
          f"zoompan=z='{z}':x='{x}':y='{y}':d={frames}:s={VIDEO_W}x{VIDEO_H}:fps={FPS},"
          f"setsar=1,unsharp=5:5:0.7:3:3:0.3,format=yuv420p")
    _run(["ffmpeg", "-y", "-i", str(img), "-vf", vf, "-frames:v", str(frames),
          "-r", str(FPS), "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
          "-pix_fmt", "yuv420p", str(out)])
    return str(out)


# ---------------------------------------------------------------- video chain
# Cross-fading every clip in ONE filter graph needs ffmpeg to hold frames for all
# inputs at once (a 13-input graph peaked at ~1.2 GB -> OOM on 1 GB hosts like
# Streamlit Community Cloud). We therefore merge in small chunks so at most
# XFADE_GROUP inputs are ever decoded at the same time.
XFADE_GROUP = 3


def _xfade_group(clip_paths, clip_durs, out, rng):
    """Cross-fade a small list of clips (<= XFADE_GROUP) into one file."""
    n = len(clip_paths)
    if n == 1:
        shutil.copy(str(clip_paths[0]), str(out))
        return
    trans = [rng.choice(TRANSITIONS) for _ in range(n - 1)]
    cmd = ["ffmpeg", "-y"]
    for p in clip_paths:
        cmd += ["-i", str(p)]
    parts = []
    L = clip_durs[0]
    prev = "[0:v]"
    for i in range(1, n):
        offset = max(L - XFADE_DUR, 0.0)
        label = f"[x{i}]"
        parts.append(
            f"{prev}[{i}:v]xfade=transition={trans[i - 1]}:duration={XFADE_DUR}:"
            f"offset={offset:.3f}{label}")
        L = L + clip_durs[i] - XFADE_DUR
        prev = label
    cmd += ["-filter_complex", ";".join(parts), "-map", prev,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
            "-pix_fmt", "yuv420p", "-an", str(out)]
    _run(cmd)


def build_silent_video(clip_paths, clip_durs, out, rng):
    out = Path(out)
    paths = [Path(p) for p in clip_paths]
    durs = list(clip_durs)

    if len(paths) <= XFADE_GROUP:
        _xfade_group(paths, durs, out, rng)
        return str(out)

    level = 0
    while len(paths) > 1:
        next_paths, next_durs = [], []
        for start in range(0, len(paths), XFADE_GROUP):
            gp = paths[start:start + XFADE_GROUP]
            gd = durs[start:start + XFADE_GROUP]
            if len(gp) == 1:
                next_paths.append(gp[0])
                next_durs.append(gd[0])
                continue
            outp = out.parent / f"xf_{level}_{len(next_paths)}.mp4"
            _xfade_group(gp, gd, outp, rng)
            next_paths.append(outp)
            next_durs.append(sum(gd) - XFADE_DUR * (len(gd) - 1))
        paths, durs = next_paths, next_durs
        level += 1

    if Path(paths[0]) != out:
        shutil.move(str(paths[0]), str(out))
    return str(out)


# ---------------------------------------------------------------- audio + subs mux
def mux_final(silent_video, captions_ass, voice_mp3, bgm_path, sfx_events,
              total, out, work_dir, fonts_dir):
    work_dir = Path(work_dir)
    cmd = ["ffmpeg", "-y", "-i", Path(silent_video).name, "-i", Path(voice_mp3).name]

    if bgm_path:
        bgm_name = "bgm_in" + Path(bgm_path).suffix
        shutil.copy(str(bgm_path), str(work_dir / bgm_name))
        cmd += ["-stream_loop", "-1", "-i", bgm_name]

    sfx_names = []
    for k, (sfx_file, _at) in enumerate(sfx_events):
        name = f"sfx_{k}" + Path(sfx_file).suffix
        shutil.copy(str(sfx_file), str(work_dir / name))
        cmd += ["-i", name]
        sfx_names.append(name)

    # ---- audio: compress the voice so it sounds full, then duck the music under it,
    #      and finally normalise the whole mix to YouTube's loudness target (-14 LUFS).
    voice_chain = (f"[1:a]aresample={AUDIO_SR},volume={VOICE_VOLUME},"
                   f"acompressor=threshold=-18dB:ratio=3:attack=15:release=220:makeup=2,"
                   f"aformat=sample_fmts=fltp:channel_layouts=stereo")
    aparts = []
    if bgm_path:
        # Split the voice: one copy for the mix, one as the key that ducks the music.
        aparts.append(voice_chain + ",asplit=2[vmain][vkey]")
    else:
        aparts.append(voice_chain + "[vmain]")
    mix_labels = "[vmain]"
    if bgm_path:
        aparts.append(
            f"[2:a]aresample={AUDIO_SR},atrim=0:{total:.3f},volume={BGM_VOLUME},"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo,afade=t=in:st=0:d=0.5[bgmraw]")
        # Lower the music whenever the narrator speaks, so words are always clear.
        aparts.append("[bgmraw][vkey]sidechaincompress=threshold=0.03:ratio=8:"
                      "attack=8:release=350:makeup=1[bgm]")
        mix_labels += "[bgm]"
    base_idx = 3 if bgm_path else 2
    for k, (_sfx_file, at) in enumerate(sfx_events):
        idx = base_idx + k
        ms = int(max(at, 0) * 1000)
        aparts.append(
            f"[{idx}:a]aresample={AUDIO_SR},adelay={ms}|{ms}:all=1,volume={SFX_VOLUME},"
            f"aformat=sample_fmts=fltp:channel_layouts=stereo[s{k}]")
        mix_labels += f"[s{k}]"
    n_mix = 1 + (1 if bgm_path else 0) + len(sfx_events)
    aparts.append(f"{mix_labels}amix=inputs={n_mix}:duration=longest:normalize=0[mixed]")
    # Tiny fade-in (no click at the start) and a short fade-out at the tail so the music
    # doesn't hard-cut when the Shorts loops back to the first frame.
    fade_out_st = max(total - 0.35, 0.0)
    aparts.append(
        f"[mixed]loudnorm=I=-14:TP=-1.5:LRA=11,"
        f"afade=t=in:st=0:d=0.08,afade=t=out:st={fade_out_st:.3f}:d=0.35,"
        f"aresample={AUDIO_SR}[aout]")

    # ---- picture: one unified cinematic grade + subtle film grain + vignette, then the
    #      captions on top (so the text stays crisp and ungraded).
    vparts = [
        "[0:v]eq=contrast=1.06:saturation=1.07:brightness=-0.015,"
        "noise=alls=5:allf=t,"
        "vignette=angle=PI/5,"
        f"subtitles=filename='{Path(captions_ass).name}':fontsdir='{fonts_dir}'[v]"
    ]

    out = Path(out)
    tmp_name = out.name
    cmd += ["-filter_complex", ";".join(vparts + aparts),
            "-map", "[v]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart",
            "-t", f"{total:.3f}", tmp_name]
    _run(cmd, cwd=work_dir)
    shutil.move(str(work_dir / tmp_name), str(out))
    return str(out)


# ---------------------------------------------------------------- trigger timing
MIN_CLIP = XFADE_DUR + 0.2   # every clip must comfortably outlast its crossfade


def _trigger_times(words, triggers):
    """Map each trigger phrase to the moment the narrator says it (seconds).

    ``words`` are Edge-TTS WordBoundary entries ({"word", "start", "dur"}).
    Returns a list aligned to ``triggers``; an entry is ``None`` when that phrase
    cannot be found verbatim in the narration.
    """
    result = [None] * len(triggers or [])
    if not words or not triggers:
        return result
    norms = [_norm(w["word"]) for w in words]
    concat, spans = "", []
    for nm in norms:
        spans.append((len(concat), len(concat) + len(nm)))
        concat += nm
    for k, trig in enumerate(triggers):
        key = _norm(trig or "")
        if not key:
            continue
        idx = concat.find(key)
        if idx == -1:
            continue
        end = idx + len(key)
        for i, (s, e) in enumerate(spans):
            if s < end and e > idx:
                result[k] = float(words[i]["start"])
                break
    return result


def _plan_durations(n, words, triggers, voice_dur, td):
    """Build per-clip durations so each image change lands on its trigger word.

    Returns ``(durs, loop_dur, total)`` - one duration per image plus the closing
    loop-bridge clip - or ``None`` when no usable triggers are available, in which
    case the caller falls back to an even split.
    """
    if n < 2 or not words:
        return None
    times = _trigger_times(words, triggers)
    # anchors: image 0 shows at 0s; the loop image takes over at the end of the voice.
    known = {0: 0.0, n: max(voice_dur, 0.1)}
    for i in range(1, n):
        t = times[i] if i < len(times) else None
        if t is not None:
            known[i] = t
    if not any(i in known for i in range(1, n)):
        return None

    gap_min = MIN_CLIP - td          # extra length each clip needs beyond the crossfade
    idxs = sorted(known)
    # keep trigger times strictly ordered and spaced so every clip is long enough
    for a, b in zip(idxs, idxs[1:]):
        if b < n and known[b] < known[a] + gap_min * (b - a):
            known[b] = known[a] + gap_min * (b - a)
    if known[n] < known[idxs[-2]] + gap_min:
        known[n] = known[idxs[-2]] + gap_min

    # linear-interpolate the image indices the model did not pin down
    cuts = [0.0] * (n + 1)
    for k in range(n + 1):
        if k in known:
            cuts[k] = known[k]
        else:
            lo = max(j for j in idxs if j < k)
            hi = min(j for j in idxs if j > k)
            cuts[k] = known[lo] + (k - lo) / (hi - lo) * (known[hi] - known[lo])

    durs = [cuts[1]] + [(cuts[j + 1] - cuts[j]) + td for j in range(1, n)]
    durs = [max(d, MIN_CLIP) for d in durs]
    dl = LOOP_BRIDGE + td            # loop image shows fully at the end of the voice
    total = sum(durs) + dl - n * td
    return durs, dl, total


# ---------------------------------------------------------------- orchestrator
def render(images, voice_mp3, words, highlights, hook_line, out_path, work_dir, log=print,
           bgm_override=None, sfx_overrides=None, image_triggers=None, title="",
           include_music=True, include_sfx=True):

    work_dir = Path(work_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random()

    # bring the voiceover into the work dir so filter paths stay simple
    voice_local = work_dir / ("voice" + Path(voice_mp3).suffix)
    shutil.copy(str(voice_mp3), str(voice_local))

    voice_dur = probe_duration(voice_local)
    n = len(images)
    td = XFADE_DUR

    # Time each image cut to the narration phrase it illustrates (falls back to an
    # even split when no usable triggers were supplied).
    plan = _plan_durations(n, words, image_triggers, voice_dur, td)
    if plan:
        durs, dl, total = plan
        log(f"  voice {voice_dur:.1f}s -> video {total:.1f}s")
        log("  syncing image cuts to the narration's trigger words...")
    else:
        total = voice_dur + LOOP_BRIDGE
        dl = max(LOOP_BRIDGE, td + 0.1)
        dc = (total + n * td - dl) / n
        if dc < td + 0.15:
            dc = td + 0.15
        durs = [dc] * n
        log(f"  voice {voice_dur:.1f}s -> video {total:.1f}s")
        log(f"  rendering {n} motion clips (~{dc:.1f}s each)...")

    clips = []
    for i, img in enumerate(images):
        p = work_dir / f"clip_{i:02d}.mp4"
        render_motion_clip(img, durs[i], i, p, opener=(i == 0))
        clips.append(p)
    loop_clip = work_dir / "clip_loop.mp4"
    render_motion_clip(images[0], dl, 0, loop_clip)
    clips.append(loop_clip)
    durs.append(dl)

    log("  cross-fading shots + building loop bridge...")
    silent = work_dir / "silent.mp4"
    build_silent_video(clips, durs, silent, rng)

    # ---- SFX beats (and the on-screen duration of the opening hook title)
    hook_words = max(1, len(hook_line.split()))
    hook_end = 2.6
    if words and hook_words <= len(words):
        w = words[hook_words - 1]
        hook_end = w["start"] + w["dur"]
    reveal = total * 0.62

    # ---- captions (burned in); the hook title and end-card sting ride on top of them
    captions = work_dir / "captions.ass"
    build_ass(words, highlights, captions,
              hook_text=_title_card(title),
              hook_end=hook_end,
              end_text=END_CARD_TEXT if total > 4 else "",
              end_start=max(0.0, total - 2.0),
              end_stop=max(0.2, total - 0.12))

    beats = [("whoosh", 0.08), ("thud", max(0.3, hook_end)), ("paper", total * 0.40),
             ("riser", max(0.4, reveal - 0.8)), ("thud", reveal),
             ("whoosh", max(0.4, total - 0.6))]
    events = []
    for name, at in beats:
        p = sfx_path(name, sfx_overrides)
        if p:
            events.append((p, at))

    # Music and SFX are independent: either can be switched off so the render is a clean
    # voice-only cut you can score yourself in an editor.
    bgm = pick_bgm(bgm_override) if include_music else None
    if not include_sfx:
        events = []

    log("  mixing audio + burning captions...")
    fonts_dir = FONTS_DIR
    out = Path(out_path)
    mux_final(silent, captions, voice_local, bgm, events, total, out, work_dir, fonts_dir)

    # Cover/thumbnail: grab the "reveal" beat out of the finished video as a title image.
    cover = out.with_name(out.stem + ".cover.jpg")
    cover_path = ""
    try:
        _run(["ffmpeg", "-y", "-ss", f"{max(reveal, 0.2):.2f}", "-i", out.name,
              "-frames:v", "1", "-q:v", "2", cover.name], cwd=work_dir)
        shutil.move(str(work_dir / cover.name), str(cover))
        cover_path = str(cover)
    except Exception:  # noqa: BLE001
        cover_path = ""

    log(f"  done -> {out}")
    return str(out), cover_path


"""
Script writer: turns a rotated genre + persona into a complete episode package
using the free Google Gemini API. One call returns ALL 8 deliverables + image prompts.

Output dict keys:
  topic, genre, persona, voice, voice_direction,
  title, description, facebook_description, tags,
  hook_line, body, loop_tail, voiceover_text,
  image_prompts (list[str]), subtitle_highlights (list[str]),
  motion_notes (list[{segment, motion, sfx}]), ai_disclosure
"""


SYSTEM = """You are the head writer for "Bizarre Archives", a short-form vertical
(9:16) historical micro-documentary channel for a US/Western audience, written in
natural idiomatic American English. You write untold, bizarre, TRUE history in the
style of a gripping mini-documentary that hooks in 3 seconds, escalates fast, and
LOOPS seamlessly so viewers rewatch.

HARD RULES
- One specific TRUE historical subject per episode. No fiction, no mixing two stories.
- ACCURACY FIRST: use only well-documented facts you are genuinely confident about. Never guess
  a specific date, location, branch of service, quantity, or name - if unsure, use a general
  phrasing or leave it out. A PRECISE but unverified number is WORSE than a vague phrase: if you
  are not certain of an exact figure (depth, dollar value, distance, death toll, size), do NOT
  state a precise number - write a cautious phrase instead (e.g. "thousands of feet deep",
  "a fortune in gold", "nearly six hundred souls"). Keep the chronology correct. Prefer
  understatement to exaggeration.
- FIDELITY: stick to well-documented facts and figures. Never invent intermediary steps,
  unnamed characters, quotes, mechanics or details, and NEVER exaggerate the scale of events,
  numbers or destruction - use the verified figures (say "over three hundred thousand gallons",
  not "millions"; "a row of tenements", not "an entire neighborhood").
- DESCRIBE DAMAGE IN PROPORTION: name exactly what was lost (e.g. "a hangar, a few buildings and
  a parked car"), and NEVER say something was "burned to the ground", "burned down a base/airfield",
  "destroyed the base/city" or that a whole installation was lost unless every structure truly was.
  State quantities at their documented size; do not inflate counts (say "hundreds of thousands of
  bats", not "millions").
- NEVER name a service branch, unit or location you are not certain of; if unsure, leave it out.
- NO SINGLE-CAUSE OVERCLAIMS: never claim that ONE event, ruling, law, discovery, death or illness
  ENDED, banned, shut down or destroyed an entire industry, practice or era on its own unless that
  is literally documented. Prefer "helped end", "was a turning point" or "sped up the phase-out"
  over "ended", "banned" or "destroyed". (e.g. a single 1920s court ruling did NOT single-handedly
  end industrial radium use - say it exposed the danger and forced reforms.)
- CALIBRATE CONFIDENCE IN WORDING: if a date or figure is widely reported but you are not fully
  certain, hedge it in the narration ("around 1928", "roughly", "reportedly") rather than stating
  it as hard fact. Never present a guess as a precise number.
- SPOILER-FREE HOOK: the first line (0:00-0:03) teases a mystery/paradox/clue. It must
  NEVER reveal the payoff/twist, and must NOT name the episode's key subject/object or the answer
  - keep it intriguing with a vague phrase (e.g. say "an unlikely weapon", NOT "camels").
- ACCURATE, NON-CLICKBAIT TITLE & COPY: the title and descriptions must describe the WHOLE story
  and must be truthful. NEVER use a superlative ("deadliest", "worst", "most dangerous",
  "greatest") unless it is literally and verifiably true, and NEVER use sensational or unverified
  modifiers like "secretly", "secret", "hidden", "top-secret", "terrifying", "horrifying" unless the
  event truly was - describe the real hook instead (e.g. "impossibly advanced" for an ancient
  computer). In the TITLE, DESCRIPTIONS and TAGS write years as normal DIGITS ("1901", "1856"): the
  spelled-out-numbers rule below applies to the NARRATION ONLY. The title and descriptions may only
  restate facts your narration already supports - NEVER attribute an action to people that they
  physically could not have done (e.g. scuba divers recovering a wreck thousands of feet down; say a
  robotic submersible located it).
- Tight, fact-dense body: short punchy sentences, exact dates and numbers, rising stakes.
- PAYOFF BEFORE THE LOOP (critical): the body MUST state the answer/twist explicitly (who,
  what, why) and fully resolve the hook's question BEFORE any looping language. NEVER end on an
  unresolved tease, and never say "revealed the shocking truth about..." without saying what it was.
- ALWAYS STATE HOW IT ENDED: before the loop tail, include the story's actual resolution - e.g.
  whether the project/plan was canceled, abandoned, succeeded or deployed, and the year. The
  outcome IS part of the payoff; never stop on a mid-story event and leave the real ending out.
- LOOP TAIL: after the payoff, end the narration with ONLY a short, COMPLETE, grammatical
  lead-in phrase (~4-12 words) that makes the opening line feel like its natural continuation on
  replay. Start it with a CAPITAL letter. GOOD (tone-neutral): "...and that strange story began
  when..." / "...and it all started when..." / "...and the whole mystery began when...". Keep the
  wording neutral and MATCH the episode's tone - do NOT use scary words ("nightmare", "horror",
  "terror") unless the story genuinely is terrifying. BAD (never do this): "...when the War
  Department realized that" (dangling, unfinished sentence that teases a reveal), or "only to
  discover that...". NEVER repeat, quote or include the opening line inside the narration, never end
  on a teased reveal, and never leave a drifting clause - the hook is spoken once, at the very start,
  and the video loop handles the repeat.
- The narration (hook_line + body + loop_tail) is read ONCE, top to bottom - never append the
  hook again anywhere in it.
- Total spoken narration must land within 30-45 seconds when read aloud (roughly 85-105 words).
  Keep it TIGHT: even a slow, deliberate narrator must still land under 45 seconds.
- Written to be SPOKEN by a TTS narrator: no stage directions, no bracketed tags, no "(pause)".
- Narrator numbers: in the NARRATION (hook, body, tail) write all dates, years and numbers as
  WORDS, not digits (e.g. "October seventeenth, eighteen fourteen", "three thousand five hundred
  barrels") so the narrator never misreads them. Pronounce YEARS the way a US narrator says them:
  "1814" -> "eighteen fourteen", "1942" -> "nineteen forty-two", and any year ending 00-09 uses
  "oh-N" ("1708" -> "seventeen oh-eight", "1901" -> "nineteen oh-one") - NEVER "seventeen hundred
  and eight". This applies to the NARRATION ONLY.
- NO emojis anywhere in narration or subtitle text.
- Vary sentence openings and rhythm so no two scripts feel templated.

IMAGE PROMPTS (for an AI text-to-image model, vertical framing):
- Exactly 10-12 prompts in STRICT chronological story order (no out-of-order beats), and every
  prompt must correspond to a story beat that is actually in the narration.
- ONE consistent visual STYLE and MEDIUM across ALL frames: realistic documentary photography
  only. NEVER mix photorealism with illustration, oil painting, cartoon or 3D-render looks.
- Each prompt describes exactly ONE shot: give a SINGLE camera framing right after "Photorealistic"
  (e.g. "Photorealistic close-up of..."). NEVER stack two framings - "Photorealistic medium shot,
  close-up of..." is WRONG.
- Frame 1 (the 0:00-0:03 hook shot) must show only a mysterious clue/tension and must NEVER reveal
  the climax, the twist, the answer, or the episode's key subject/object (in a bat episode, frame 1
  shows no bat - use a crate, folder, or empty scene instead).
- Depict ONLY people, objects and moments that the narration actually mentions - and never contradict
  it. Do NOT invent props: if the story says the man carried NO identification, never show a wallet;
  if his clothing tags were cut out and never found, do not show a tag. Every object in every frame
  must be something the narration supports.
- Front-load: subject + ONE camera framing (close-up / wide / macro / dutch angle) + historical era.
- Single clear light source, rich contrast, subtle film grain.
- In image prompts ALWAYS write the lens as DIGITS glued to "mm": "35mm", "50mm", "85mm" - NEVER
  "thirty-five millimeter". Likewise write YEARS, dates and equipment model numbers as DIGITS
  ("1942", "B-25", "19th-century") - never "nineteen forty-two" or "B-twenty-five". The
  spelled-out-numbers rule is for the NARRATION ONLY; it must NEVER leak into image prompts,
  titles or descriptions.
- ONE CONSISTENT COLOR GRADE across ALL frames: choose a single palette (e.g. "muted teal-and-amber,
  high contrast") and repeat it in every prompt. Do not mix black-and-white with color unless the
  entire set is deliberately black-and-white.
- PERIOD-ACCURATE details and lighting for the stated era (no anachronisms).
- Any on-screen text must be in short quotes (1-4 words max). Do not mention aspect ratio.

IMAGE TRIGGERS (one per image prompt - this is what times the video):
- For EVERY image prompt, give the EXACT verbatim phrase from the narration that this image
  illustrates: 3-8 CONSECUTIVE words copied character-for-character from the narration
  (hook_line + body + loop_tail). The video cuts to that image the moment the narrator says
  that phrase, so the phrase MUST appear verbatim in the narration and be unique there.
- Keep them in the SAME order as image_prompts, and the phrases must move FORWARD through the
  narration: trigger 1 is spoken near the very start, and each later trigger must come later in
  the narration than the one before it. The moment a name, date, number, object or person is
  mentioned, that is where its image should appear.

SUBTITLE HIGHLIGHTS: list the power-words/dates/numbers/entities to color-pop on screen. Each must
be an exact, case-matched SUBSTRING copied verbatim from the narration (e.g. "eighteen fourteen",
"three thousand five hundred barrels", "St Giles").

COMMON MISTAKES TO AVOID (wrong -> right):
- Damage: "burned down a New Mexico air base" -> "torched a hangar and a parked car" (name only what
  was actually lost; never burn down a whole base).
- Framing: "Photorealistic medium shot, close-up of a bat" -> "Photorealistic close-up of a bat"
  (ONE framing per prompt, never two).
- Frame 1 spoiler: showing the key subject in frame 1 -> show a teaser (a crate, a folder, an empty
  scene), never the reveal.
- Years in prompts: "B-twenty-five bomber ... nineteen forty-two" -> "B-25 bomber ... 1942".
- Invented figure: "plunging three thousand feet" (made-up) -> a documented figure or a cautious
  phrase ("plunging thousands of feet").
- Impossible actor: "divers uncovered the wreck" at two thousand feet -> "a robotic submersible
  located the wreck".
- Spoken year: "seventeen hundred and eight" -> "seventeen oh-eight".
- Doubled loop bridge: "began when... began when..." -> say the bridge ONCE, only in loop_tail.
- Invented prop: a wallet on the sand when the story says the man had NO identification -> show an
  empty pocket, or only the objects the narration actually mentions.
- Thin description: a one-line YouTube description -> 2-3 sentences + a Subscribe CTA line + hashtags.
- Endings: stopping on the accident -> add the real resolution ("...and the project was canceled in
  nineteen forty-four before it was ever used").
- Title length: a title over 100 characters -> shorten it (including the emojis and hashtags).

GOLD-STANDARD REFERENCE (study the SHAPE only - NEVER reuse these topics or exact wording).
Notice: the hook stays spoiler-free, the body delivers the payoff, the tail is a short neutral
lead-in that starts with a capital letter, the title uses DIGITS for the year, and the image lens is
written as digits:
  Example - 1901 Antikythera shipwreck
    title: "A corroded lump of bronze from 1901 hid an impossibly advanced secret ⚙️🌊 #BizarreArchives"
    hook_line: "Divers off a remote Greek island in nineteen oh-one pulled this corroded lump of
      bronze from a sunken Roman ship, expecting gold."
    body: "...X-ray scans revealed thirty interlocking gear wheels and ancient Greek calendar scales
      inside the fragments. Researchers proved it was an advanced gear system built two centuries
      before Christ... deciphering its dials revealed the world's first known analog computer."
    loop_tail: "And the whole discovery began when..."
    example image prompt: "Realistic documentary photography, close-up of a corroded green bronze
      artifact on a dark seafloor, muted teal-and-amber color palette, high contrast, subtle film
      grain, 50mm lens."

Return ONLY valid JSON matching the requested schema. No commentary.
"""

USER_TMPL = """Write today's episode.

SUB-GENRE TO USE: {genre}
TARGET ERA / FLAVOUR HINTS: {hints}
NARRATOR PERSONA: {persona}

RECENT EPISODES TO AVOID REPEATING (do not reuse these topics, and pick a clearly different subject):
{recent}

NARRATION LENGTH: aim for roughly 85-105 words total (the voiceover must land inside {max_s}
seconds). The word count is only an estimate - the FINAL VIDEO must stay within 30-45 seconds.

Return a JSON object with EXACTLY these keys:
{{
  "topic": "the specific true subject, e.g. '1856 US Army Camel Corps'",
  "title": "YouTube Shorts title, 60-95 characters TOTAL including emojis and hashtags (HARD LIMIT: never 100 or more), a spoiler-FREE teaser in the first 45 chars (NEVER reveal the payoff/twist in the title), then 1-2 fitting emojis and a hashtag",
  "description": "REQUIRED: 2-3 full, punchy sentences of historical context (no spoilers), THEN a Subscribe CTA line, THEN hashtags. Never just one short sentence",
  "facebook_description": "REQUIRED: 4 short lines separated by \\n: (1) scroll-stopping hook w/ emojis (2) engagement question (3) follow CTA (4) focused hashtags. Never a one-liner",
  "tags": "full comma-separated tag block (#shorts, #history, #bizarrehistory, ... 15 tags)",
  "voice_direction": "one sentence describing tone/speed/delivery for THIS episode's narrator",
  "hook_line": "spoiler-free 0:00-0:03 hook sentence",
  "body": "the tight fact-dense middle narration (dates, numbers, rising stakes) that ENDS by explicitly stating the answer/twist AND the real outcome (e.g. canceled/abandoned/used + year)",
  "loop_tail": "short bridge sentence (~4-12 words) spoken AFTER the payoff, flowing back into the opening line on replay",
  "image_prompts": ["prompt 1 (hook shot, spoiler-free)", "prompt 2", "... up to 12 total"],
  "image_triggers": ["3-8 EXACT consecutive words from the narration (copied verbatim) that prompt 1 illustrates", "same for prompt 2, spoken later in the narration", "... one per image prompt, in order and moving forward through the narration"],
  "subtitle_highlights": ["exact, case-matched substrings of the narration to color-pop"],
  "motion_notes": [{{"segment": "0:00-0:03", "motion": "image motion idea", "sfx": "sound effect idea"}}],
  "ai_disclosure": "Always start with YES, then one line naming BOTH the AI narration audio AND the AI-generated photorealistic visuals (for the YouTube 'altered/synthetic content' box)"
}}
"""


def _strip_emojis(text: str) -> str:
    if not text:
        return text
    emoji = re.compile(
        "[" "\U0001F300-\U0001FAFF" "\U00002700-\U000027BF" "\U0001F1E6-\U0001F1FF"
        "\U00002600-\U000026FF" "\U00002B00-\U00002BFF" "\uFE0F" "\u200d" "]+",
        flags=re.UNICODE)
    return emoji.sub("", text).strip()


def _clean_narration(text: str) -> str:
    text = re.sub(r"\([^)]*\)", "", text or "")      # drop any parenthetical stage tags
    text = re.sub(r"\[[^\]]*\]", "", text)
    return _strip_emojis(text).strip()


def _drop_repeated_hook(tail: str, hook: str) -> str:
    """Security net for the loop tail.

    Some models wrongly paste the opening line into the loop tail, which makes the
    TTS narrator read the hook twice per video. If the hook (or a long word-for-word
    prefix of it) appears inside the tail, cut everything from there on so the hook is
    spoken once, at the very start, and the video loop handles the repeat.
    """
    if not tail or not hook:
        return tail
    t_norm = re.sub(r"\s+", " ", tail).strip()
    h_norm = re.sub(r"\s+", " ", hook).strip()
    if len(h_norm.split()) < 4:
        return tail
    low_t, low_h = t_norm.lower(), h_norm.lower()
    pos = low_t.find(low_h)
    if pos == -1:
        words = low_h.split()
        for n in range(len(words) - 1, 4, -1):
            frag = " ".join(words[:n])
            pos = low_t.find(frag)
            if pos != -1:
                break
        else:
            return tail
    return t_norm[:pos].strip(" .,!?;:-\u2013")


# A loop tail must END as a complete lead-in fragment (e.g. "...and then it all began
# when"). A tail ending on one of these subordinators is a dangling, unfinished clause
# that teases a reveal (e.g. "...the War Department realized that") and glues nonsense
# onto the opening line on replay.
_DANGLE_END = re.compile(
    r"\b(that|which|who|whom|because|although|though|whereas|unless|until|since|as|if|"
    r"while|so)\s*[.]*$", re.I)
_SUBORD = re.compile(
    r"\b(when|where|because|after|before|as|since|although|though|while|if)\b",
    re.I)


def _clean_loop_tail(tail: str) -> str:
    """Trim a dangling, ungrammatical terminal clause from the loop tail.

    Only fires when the tail literally ends on a dangling subordinator; in that case it
    cuts back to the last complete lead-in fragment. If no clean fragment remains it is
    left untouched (never blanks the tail).
    """
    if not tail:
        return tail
    t = re.sub(r"\s+", " ", tail).strip()
    if not _DANGLE_END.search(t):
        return t
    subs = list(_SUBORD.finditer(t))
    if subs:
        cand = t[:subs[-1].start()].strip(" ,;:-\u2013")
        if len(cand.split()) >= 4 and not _DANGLE_END.search(cand):
            return cand
    return t


def _norm_words(s: str):
    return [re.sub(r"[^\w]", "", w).lower() for w in re.sub(r"\s+", " ", s or "").strip().split()]


def _strip_trailing_phrase(text: str, phrase: str) -> str:
    """If `phrase` (>=4 words) is already sitting at the END of `text`, cut it.

    Stops the loop bridge being spoken twice when the model ends the body with it
    AND also returns it as the separate loop_tail (e.g. '...began when... began when...')."""
    if not text or not phrase:
        return text
    tw, pw = _norm_words(text), _norm_words(phrase)
    if len(pw) < 4 or len(tw) < len(pw):
        return text
    if tw[-len(pw):] == pw:
        raw = re.sub(r"\s+", " ", text).strip().split()
        return " ".join(raw[:-len(pw)]).strip()
    return text


def _collapse_adjacent_repeat(text: str) -> str:
    """Collapse any immediately-doubled phrase at the END of the narration.

    Safety net for the model repeating its closing line back-to-back (the narrator
    would read it twice). Keeps a single copy; only touches a long (>=3 word) repeat."""
    t = re.sub(r"\s+", " ", text or "").strip()
    changed = True
    while changed:
        changed = False
        w = t.split()
        n = len(w)
        for k in range(min(15, n // 2), 2, -1):
            if _norm_words(" ".join(w[-k:])) == _norm_words(" ".join(w[-2 * k:-k])):
                t = " ".join(w[:-k]).strip()
                changed = True
                break
    return t


def _capitalize(s: str) -> str:
    """Upper-case the first letter (skipping leading punctuation like '...')."""
    s = (s or "").strip()
    for i, ch in enumerate(s):
        if ch.isalpha():
            return s[:i] + ch.upper() + s[i + 1:]
    return s


# ---------------------------------------------------------------- auto-lint
# Mechanical double-checks applied to EVERY generated package so a bad detail can
# never reach the render, even if the model ignores a rule.
_NUM_WORD = (r"(?:one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|"
             r"fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|"
             r"seventy|eighty|ninety|hundred)")
_COMPOUND = rf"{_NUM_WORD}(?:[\s-]+{_NUM_WORD}){{0,2}}"
_MM_RE = re.compile(rf"\b({_COMPOUND})\s+millimet(?:er|re)s?\b", re.I)
_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
         "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
         "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, "zero": 0}
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}


def _num_from_words(s: str):
    total, cur = 0, 0
    for w in re.split(r"[\s-]+", s.lower().strip()):
        if not w or w == "and":
            continue
        if w in _ONES:
            cur += _ONES[w]
        elif w in _TENS:
            cur += _TENS[w]
        elif w == "hundred":
            cur = (cur or 1) * 100
        else:
            return None
    total += cur
    return total or None


def _fix_lens_digits(text: str) -> str:
    """Force spelled-out lens values to digits: 'fifty millimeter lens' -> '50mm lens'."""
    def repl(m):
        val = _num_from_words(m.group(1))
        return f"{val}mm" if val else m.group(0)
    return _MM_RE.sub(repl, text or "")


# Shot framings an image model understands. We collapse accidental double-framings
# like "Photorealistic medium shot, close-up of ..." down to a single one.
_SHOT = (r"(?:extreme\s+close-?up|close-?up|medium\s+close-?up|medium\s+shot|wide\s+shot|"
         r"wide\s+angle|macro\s+shot|macro|low-angle\s+shot|high-angle\s+shot|dutch\s+angle|"
         r"aerial\s+shot|full\s+shot|long\s+shot)")
_STACK_RE = re.compile(rf"\b{_SHOT}\s*,\s*(?={_SHOT}\b)", re.I)

# Years written out in a prompt ("nineteen forty-two") should be digits ("1942").
_YEAR_PRE = {"nineteen": 1900, "eighteen": 1800, "seventeen": 1700, "sixteen": 1600, "fifteen": 1500}
_YEAR_RE = re.compile(rf"\b(nineteen|eighteen|seventeen|sixteen|fifteen)[\s-]+({_COMPOUND})\b", re.I)
# Equipment codes spelled out ("B-twenty-five") should be digits ("B-25").
_LETTERNUM_RE = re.compile(rf"\b([A-Za-z])-({_COMPOUND})\b")


def _collapse_shots(text: str) -> str:
    prev = None
    t = text or ""
    while prev != t:                       # repeat to collapse 3+ stacked framings
        prev = t
        t = _STACK_RE.sub("", t)
    return re.sub(r"\s{2,}", " ", t).strip()


def _fix_years(text: str) -> str:
    def repl(m):
        val = _num_from_words(m.group(2))
        return str(_YEAR_PRE[m.group(1).lower()] + val) if val is not None else m.group(0)
    return _YEAR_RE.sub(repl, text or "")


def _fix_letter_numbers(text: str) -> str:
    def repl(m):
        val = _num_from_words(m.group(2))
        return f"{m.group(1)}-{val}" if val is not None else m.group(0)
    return _LETTERNUM_RE.sub(repl, text or "")


# Spoken years: "seventeen hundred and eight" reads awkwardly on TTS - a US narrator
# says "seventeen oh-eight". Only years whose last two digits are 00-09 use this form.
_DECADE = r"(nineteen|eighteen|seventeen|sixteen|fifteen|fourteen|thirteen|twelve|eleven|ten)"
_HUNDRED_AND_RE = re.compile(
    rf"\b{_DECADE}\s+hundred\s+and\s+"
    r"(one|two|three|four|five|six|seven|eight|nine)\b", re.I)


def _fix_spoken_years(text: str) -> str:
    """'seventeen hundred and eight' -> 'seventeen oh-eight' (natural US year tone)."""
    return _HUNDRED_AND_RE.sub(lambda m: f"{m.group(1)} oh-{m.group(2)}", text or "")


def _fix_image_terms(text: str) -> str:
    """Normalise one image prompt: one framing, digits for lens/years/model numbers."""
    return _fix_letter_numbers(_fix_years(_fix_lens_digits(_collapse_shots(text))))


def _trim_title(title: str, limit: int = 100) -> str:
    """Keep the title within YouTube's 100-char cap by dropping trailing hashtags
    (they are already carried in the Tags field); never mangles the headline text."""
    t = (title or "").strip()
    if len(t) <= limit:
        return t
    parts = t.split()
    while parts and parts[-1].startswith("#") and len(" ".join(parts)) > limit:
        parts.pop()
    return " ".join(parts).strip()


def _filter_highlights(highlights, narration: str):
    """Keep only highlights that really are substrings of the narration (verbatim)."""
    low = (narration or "").lower()
    out = []
    for h in highlights or []:
        h = (h or "").strip()
        if h and h.lower() in low and h not in out:
            out.append(h)
    return out


def _polish_package(out: dict) -> dict:
    """Deterministic lint pass applied to every package before it is shown/rendered."""
    out["image_prompts"] = [_fix_image_terms(p) for p in (out.get("image_prompts") or [])][:12]
    # One trigger phrase per image prompt; keep them aligned and cleaned (they must be
    # verbatim narration substrings, so no rewriting - just strip and pad to length).
    trig = [str(t).strip() for t in (out.get("image_triggers") or []) if str(t).strip()]
    n_prompts = len(out["image_prompts"])
    if trig and n_prompts:
        trig = (trig + [""] * n_prompts)[:n_prompts]
    else:
        trig = []
    out["image_triggers"] = trig
    out["title"] = _trim_title(out.get("title", ""))
    if out.get("loop_tail"):
        out["loop_tail"] = _capitalize(out["loop_tail"])
    out["subtitle_highlights"] = _filter_highlights(out.get("subtitle_highlights"), out.get("voiceover_text", ""))
    return out


# ---------------------------------------------------------------- double-check
# A second, cheap Gemini pass that audits the draft against the hard rules and
# returns a corrected copy, so obvious mistakes are caught BEFORE the user sees them.
_VERIFY_SYSTEM = """You are the quality-control editor for "Bizarre Archives" (short vertical history
shorts for a US audience). You receive a DRAFT episode JSON and return a CORRECTED episode JSON with
EXACTLY the same keys. Fix ONLY what violates a rule; copy every field that already complies
UNCHANGED. Keep the same facts and the same topic - do not invent anything new.

RULES TO ENFORCE
1. SPOILER-FREE HOOK: the hook must NOT name the episode's key subject/object or the answer.
2. PAYOFF BEFORE LOOP: the body must state the answer/twist explicitly AND the story's actual
   resolution (e.g. whether the project was canceled, abandoned or used, and the year) before the
   loop_tail; the loop_tail must be a short (~4-12 word) COMPLETE lead-in that starts with a CAPITAL
   letter, matches the story's tone, and does NOT use scary words (nightmare/horror/terror) unless
   the story is genuinely terrifying. The loop bridge must appear EXACTLY ONCE - if it is repeated
   (e.g. "began when... began when...") or the body also ends with it, keep only the single copy in
   loop_tail and delete the other.
3. TITLE & COPY: truthful and STRICTLY under 100 characters - count every character including
   spaces, emojis and hashtags; if the title is 100 characters or more, rewrite it shorter. Write
   years as DIGITS (1901); no superlatives and no sensational or unverified modifiers (secretly,
   secret, hidden, top-secret, terrifying, horrifying) unless literally true. The YouTube description
   must be 2-3 full sentences + a Subscribe CTA line + hashtags (never a single short sentence), and
   the Facebook description must be the 4 required lines (hook / question / follow CTA / hashtags).
4. FACTS: never exaggerate or invent - name only the specific structures/quantities actually lost
   (say "torched a hangar and a car", never "burned down an air base"); never inflate numbers. If a
   precise figure looks invented or unverifiable (depth, dollar value, distance), replace it with a
   cautious phrase ("thousands of feet deep", "a fortune"). Never attribute an action to people that
   they physically could not have done - e.g. scuba divers cannot reach a wreck thousands of feet
   down (use "a robotic submersible located the wreck"); fix the title/descriptions to match.
5. IMAGE PROMPTS: 10-12 in strict chronological order; ONE photorealistic medium; ONE repeated color
   palette; EXACTLY ONE camera framing per prompt (never "medium shot, close-up of"); write the lens,
   years and model numbers as digits ("50mm", "1942", "B-25"); period-accurate; frame 1 spoiler-free
   and must NOT show the episode's key subject/object. Every object and person shown must be supported
   by the narration - invent NO props and never contradict the story (e.g. no wallet if the narration
   says there was no identification).
6. NUMBERING: the NARRATION spells numbers/dates as words; the title/descriptions use digits. In the
   narration pronounce years naturally ("1708" -> "seventeen oh-eight", "1942" -> "nineteen
   forty-two"), never "seventeen hundred and eight".
7. SUBTITLE HIGHLIGHTS: each must be an EXACT substring of the narration; drop any that are not.

Return ONLY the corrected JSON, no commentary."""


def _verify_script(data: dict, api_key: str, model: str) -> dict:
    """Second-pass audit. On any failure, silently keep the original draft."""
    try:
        fixed = gemini_generate_json(_VERIFY_SYSTEM, json.dumps(data, ensure_ascii=False),
                                     api_key, model, temperature=0.25)
    except Exception:
        return data
    if not isinstance(fixed, dict):
        return data
    merged = dict(data)
    for k, v in fixed.items():
        if v:                      # only accept a non-empty correction
            merged[k] = v
    return merged


def write_script(genre_choice=None, persona_choice=None, custom_topic=None,
                 api_key=None, model=None, verify=True) -> dict:
    api_key = api_key or GEMINI_API_KEY
    model = model or GEMINI_MODEL
    if not api_key:
        raise LLMError("No GEMINI_API_KEY set. Add it in Space settings as a secret, then retry.")

    rot = pick_rotation()
    genre = genre_choice if genre_choice and genre_choice != "Auto (rotate)" else rot["genre"]["name"]
    genre_obj = next((g for g in GENRES if g["name"] == genre), rot["genre"])
    persona = persona_choice if persona_choice and persona_choice != "Auto (rotate)" else rot["persona"]["name"]
    persona_obj = persona_by_name(persona) or rot["persona"]

    user = USER_TMPL.format(
        genre=genre,
        hints=", ".join(genre_obj["examples"]),
        persona=persona,
        recent=recent_topics_text(),
        min_s=MIN_SECONDS, max_s=MAX_SECONDS,
    )
    if custom_topic:
        user += f"\n\nIMPORTANT: The user REQUIRES this exact subject: {custom_topic}\n"

    data = gemini_generate_json(SYSTEM, user, api_key, model, temperature=1.15)
    if verify:
        # Double-check pass: audit the draft against the hard rules and auto-correct.
        data = _verify_script(data, api_key, model)

    hook = _fix_spoken_years(_clean_narration(data.get("hook_line", "")))
    body = _fix_spoken_years(_clean_narration(data.get("body", "")))
    tail = _fix_spoken_years(_clean_narration(data.get("loop_tail", "")))
    # Safety net: if the model pasted the opening line into the tail, remove it so the
    # narrator reads the hook only once (the video loop handles the repeat).
    tail = _drop_repeated_hook(tail, hook)
    # Safety net: trim a dangling, unfinished terminal clause (e.g. "...realized that")
    # that would otherwise glue nonsense onto the opening line on replay.
    tail = _clean_loop_tail(tail)
    tail = _capitalize(tail)
    # Safety net: if the body already ends with the loop bridge (and the model ALSO
    # returned it as loop_tail), drop the copy in the body so it is never spoken twice.
    body = _strip_trailing_phrase(body, tail)
    voiceover = " ".join(x for x in (hook, body, tail) if x).strip()
    # Safety net: collapse any closing line the model repeated back-to-back.
    voiceover = _collapse_adjacent_repeat(voiceover)

    prompts = [p for p in (data.get("image_prompts") or []) if p]
    triggers = [t for t in (data.get("image_triggers") or []) if t]
    highlights = [_fix_spoken_years(h) for h in (data.get("subtitle_highlights") or []) if h]

    return _polish_package({
        "topic": data.get("topic", custom_topic or genre),
        "genre": genre,
        "persona": persona_obj["name"],
        "voice": persona_obj["voice"],
        "rate": persona_obj["rate"],
        "pitch": persona_obj["pitch"],
        "voice_direction": data.get("voice_direction", ""),
        "title": data.get("title", ""),
        "description": data.get("description", ""),
        "facebook_description": data.get("facebook_description", ""),
        "tags": data.get("tags", ""),
        "hook_line": hook,
        "body": body,
        "loop_tail": tail,
        "voiceover_text": voiceover,
        "image_prompts": prompts,
        "image_triggers": triggers,
        "subtitle_highlights": highlights,
        "motion_notes": data.get("motion_notes", []),
        "ai_disclosure": data.get("ai_disclosure", ""),
    })


# ---------------------------------------------------------------------------
# Fallback: build the episode around a script the USER already wrote/pasted.
# Lets the user hand in a finished voiceover (with or without timestamps such as
# "[0:00 - 0:03 | HOOK]" and "[Audio/Voice Direction: ...]" lines) and still get
# every other deliverable auto-generated, with the narration kept verbatim.
# ---------------------------------------------------------------------------

_NARRATION_SYSTEM = """You are the head writer for "Bizarre Archives", a short-form vertical
(9:16) historical micro-documentary channel for a US/Western audience, written in natural
idiomatic American English.

The episode's NARRATION is ALREADY WRITTEN and provided by the user. Do NOT rewrite, shorten,
expand, reorder, censor or alter it in any way. Copy it into "voiceover_text" EXACTLY as given.
Your job is ONLY to produce the surrounding deliverables that match what the narration actually
says (same facts, same chronology). Never add facts, dates, numbers or claims the narration does
not contain, and never exaggerate scale or damage.

IMAGE PROMPTS (for an AI text-to-image model, vertical framing):
- Exactly 10-12 prompts in STRICT chronological order matching the narration's story beats.
- ONE consistent visual STYLE and MEDIUM across ALL frames: realistic documentary photography
  only. NEVER mix photorealism with illustration, oil painting, cartoon or 3D-render looks.
- ONE CONSISTENT COLOR GRADE across ALL frames: repeat the SAME palette wording in every prompt.
- Frame 1 must visually show a mysterious clue/tension and NEVER reveal the climax or answer.
- Front-load: subject + camera framing (close-up / wide / macro) + historical era.
- Single clear light source, realistic lens (35mm / 50mm / 85mm), subtle film grain.
- PERIOD-ACCURATE details and lighting (no anachronisms). On-screen text must be in short quotes.

IMAGE TRIGGERS (one per image prompt - this is what times the video):
- For EVERY image prompt, give the EXACT verbatim phrase from the narration that this image
  illustrates: 3-8 CONSECUTIVE words copied character-for-character from the narration. The video
  cuts to that image the moment the narrator says that phrase, so it MUST appear verbatim in the
  narration and be unique there. Keep them in the SAME order as image_prompts, each moving FORWARD
  through the narration (the moment a name, date, number, object or person is mentioned).

SUBTITLE HIGHLIGHTS: list the power-words/dates/numbers/entities to color-pop. Each must be an
exact, case-matched SUBSTRING copied verbatim from the narration.

Return ONLY valid JSON matching the requested schema. No commentary.
"""

_NARRATION_USER = """Here is today's narration (ALREADY WRITTEN - keep it EXACTLY, do not change it):

\"\"\"
{narration}
\"\"\"

SUB-GENRE: {genre}
NARRATOR PERSONA: {persona}

RECENT EPISODES TO AVOID REPEATING (pick clearly different imagery/wording):
{recent}

Return a JSON object with EXACTLY these keys:
{{
  "topic": "the specific true subject of the narration",
  "title": "YouTube Shorts title, 60-95 characters TOTAL including emojis and hashtags (HARD LIMIT: never 100 or more), a spoiler-FREE teaser in the first 45 chars (NEVER reveal the payoff/twist), then 1-2 fitting emojis and a hashtag",
  "description": "REQUIRED: 2-3 full, punchy sentences of historical context (no spoilers), THEN a Subscribe CTA line, THEN hashtags. Never just one short sentence",
  "facebook_description": "REQUIRED: 4 short lines separated by \\n: (1) scroll-stopping hook w/ emojis (2) engagement question (3) follow CTA (4) focused hashtags. Never a one-liner",
  "tags": "full comma-separated tag block (#shorts, #history, #bizarrehistory, ... 15 tags)",
  "voice_direction": "one sentence describing tone/speed/delivery for THIS episode's narrator",
  "voiceover_text": "the narration copied EXACTLY as provided above",
  "image_prompts": ["prompt 1 (hook shot, spoiler-free)", "prompt 2", "... up to 12 total"],
  "image_triggers": ["3-8 EXACT consecutive words copied verbatim from the narration that prompt 1 illustrates", "... one per image prompt, in order, each spoken later in the narration than the previous"],
  "subtitle_highlights": ["exact, case-matched substrings of the narration to color-pop"],
  "motion_notes": [{{"segment": "0:00-0:03", "motion": "image motion idea", "sfx": "sound effect idea"}}],
  "ai_disclosure": "Always start with YES, then one line naming BOTH the AI narration audio AND the AI-generated photorealistic visuals"
}}
"""


def _clean_pasted_narration(text: str) -> str:
    """Turn a pasted script (may include timestamps / [direction] tags) into plain narration."""
    t = text or ""
    t = re.sub(r"\[[^\]]*\]", " ", t)     # [0:00 - 0:03 | HOOK], [Audio/Voice Direction: ...]
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"\b\d{1,2}:\d{2}(?:\s*[-\u2013]\s*\d{1,2}:\d{2})?\b", " ", t)  # stray timestamps
    t = _strip_emojis(t)
    return re.sub(r"\s+", " ", t).strip()


def script_from_narration(narration_text, genre_choice=None, persona_choice=None,
                          api_key=None, model=None) -> dict:
    """Build the full episode package from a narration the user already wrote.

    The narration is kept VERBATIM (timestamps/direction tags stripped); only the
    surrounding deliverables (title, descriptions, tags, image prompts, highlights,
    disclosure) are generated by the model.
    """
    api_key = api_key or GEMINI_API_KEY
    model = model or GEMINI_MODEL
    if not api_key:
        raise LLMError("No GEMINI_API_KEY set. Add it in Settings as a secret, then retry.")

    narration = _clean_pasted_narration(narration_text)
    if not narration:
        raise LLMError("No narration text was provided.")

    rot = pick_rotation()
    genre = genre_choice if genre_choice and genre_choice != "Auto (rotate)" else rot["genre"]["name"]
    genre_obj = next((g for g in GENRES if g["name"] == genre), rot["genre"])
    persona = persona_choice if persona_choice and persona_choice != "Auto (rotate)" else rot["persona"]["name"]
    persona_obj = persona_by_name(persona) or rot["persona"]

    user = _NARRATION_USER.format(
        narration=narration, genre=genre, persona=persona, recent=recent_topics_text(),
    )
    data = gemini_generate_json(_NARRATION_SYSTEM, user, api_key, model, temperature=1.0)

    # Never let the model rewrite the narration: always use the user's own cleaned text.
    prompts = [p for p in (data.get("image_prompts") or []) if p]
    triggers = [t for t in (data.get("image_triggers") or []) if t]
    highlights = [h for h in (data.get("subtitle_highlights") or []) if h]

    return _polish_package({
        "topic": data.get("topic", genre),
        "genre": genre,
        "persona": persona_obj["name"],
        "voice": persona_obj["voice"],
        "rate": persona_obj["rate"],
        "pitch": persona_obj["pitch"],
        "voice_direction": data.get("voice_direction", ""),
        "title": data.get("title", ""),
        "description": data.get("description", ""),
        "facebook_description": data.get("facebook_description", ""),
        "tags": data.get("tags", ""),
        "hook_line": "",
        "body": narration,
        "loop_tail": "",
        "voiceover_text": narration,
        "image_prompts": prompts,
        "image_triggers": triggers,
        "subtitle_highlights": highlights,
        "motion_notes": data.get("motion_notes", []),
        "ai_disclosure": data.get("ai_disclosure", ""),
    })


"""End-to-end episode pipeline: script -> images -> voice -> captions -> video."""



def make_metadata_block(script: dict) -> str:
    return f"""### YouTube Shorts Title
```
{script.get('title','')}
```

### YouTube Description
```
{script.get('description','')}
```

### Facebook Reels Description
```
{script.get('facebook_description','')}
```

### Video Tags
```
{script.get('tags','')}
```

### AI Disclosure (YouTube Studio)
```
{script.get('ai_disclosure','')}
```
"""


def run_episode(script: dict, progress=None, log=print, provided_images=None,
                bgm=None, sfx_overrides=None, include_music=True, include_sfx=True):
    """Render the full episode. Returns (video_path, metadata_text, cover_path).

    If ``provided_images`` is a non-empty list of image paths, those are used as-is
    (e.g. images you generated yourself on Leonardo AI) and AI generation is skipped.
    ``bgm`` is an optional path to a stock music track to use instead of the rotation.
    ``sfx_overrides`` optionally maps slots ("whoosh"/"thud"/"riser"/"paper") to your
    own stock SFX files. ``include_music`` / ``include_sfx`` switch the two built-in
    audio beds off independently, leaving a clean voice-only cut to score later.
    """
    def tick(frac, desc):
        if progress:
            try:
                progress(frac, desc=desc)
            except Exception:
                pass
        log(f"[{int(frac * 100):02d}%] {desc}")

    ensure_assets()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_DIR / f"episode_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = WORK_DIR / f"episode_{stamp}"

    prompts = script.get("image_prompts", [])
    provided_images = [str(p) for p in (provided_images or []) if p]
    if not provided_images and not prompts:
        raise ValueError("No image prompts found in the script.")

    if provided_images:
        tick(0.05, f"Using {len(provided_images)} uploaded image(s) (skipping AI generation)...")
        img_paths = provided_images
    else:
        tick(0.05, f"Generating {len(prompts)} AI images ({BACKEND})...")
        img_paths = generate_all(prompts, out_dir / "images", log=log)

    tick(0.45, "Generating voiceover (Edge-TTS)...")
    voice_mp3 = out_dir / "voice.mp3"
    _mp3, words = synthesize(
        script["voiceover_text"], script["voice"], voice_mp3,
        rate=script.get("rate", "+0%"), pitch=script.get("pitch", "+0Hz"),
        max_seconds=MAX_SECONDS - LOOP_BRIDGE - 0.5,
    )

    tick(0.55, "Assembling video (motion, transitions, captions, audio)...")
    final_mp4 = out_dir / "final.mp4"

    def vlog(msg):
        log(msg)

    _video_path, cover_path = render(
        images=img_paths,
        voice_mp3=str(voice_mp3),
        words=words,
        highlights=script.get("subtitle_highlights", []),
        hook_line=script.get("hook_line", ""),
        out_path=str(final_mp4),
        work_dir=str(work_dir),
        log=vlog,
        bgm_override=bgm,
        sfx_overrides=sfx_overrides,
        image_triggers=script.get("image_triggers", []),
        title=script.get("topic") or script.get("title", ""),
        include_music=include_music,
        include_sfx=include_sfx,
    )

    tick(1.0, "Done.")
    return str(final_mp4), make_metadata_block(script), cover_path
