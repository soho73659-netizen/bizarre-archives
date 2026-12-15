"""Script generation.

Priority order:
  1. Groq free tier (GROQ_API_KEY)          - free, no card required
  2. Google Gemini free tier (GEMINI_API_KEY)
  3. Offline fallback                       - built-in topic bank, no keys needed

Returns a dict: {title, description, tags, scenes:[{text, keywords}]}
"""
from __future__ import annotations

import json
import random
import re

import requests

PROMPT = """You write YouTube Shorts documentary-explainer scripts (calm, curious, \
"how did this happen" tone). Topic: {topic}

Rules:
- 6 to 8 scenes. TOTAL narration 120-160 words (about 55-75 seconds spoken).
- Scene 1 MUST be a scroll-stopping hook (a surprising question or fact).
- Each scene is 1-2 spoken sentences of narration only.
- No emojis, no on-screen directions, no hashtags inside the narration.
- Give each scene 2-3 SHORT, DIFFERENT b-roll search terms (concrete nouns/places), \
so no two scenes ever look the same.

Return STRICT JSON only, no markdown:
{{
  "title": "under 70 chars, curiosity-driven",
  "description": "2-3 sentence YouTube description",
  "tags": ["6-10 lowercase tags"],
  "scenes": [
    {{"text": "spoken narration for scene 1", "keywords": ["2-3 short b-roll search terms"]}}
  ]
}}"""

# Ready-made topics so the pipeline works with zero keys / zero config.
# Each scene carries its own b-roll keywords (this is what makes the visuals vary).
TOPIC_BANK = [
    {
        "title": "The Lake That Swallowed 11 Barges",
        "scenes": [
            ("In 1980, a drilling rig on Louisiana's Lake Peigneur punched straight through into a salt mine, 400 metres below.",
             ["oil rig lake", "drilling platform"]),
            ("The lake began draining like a bathtub, dragging its boats down with it.",
             ["whirlpool water", "draining lake"]),
            ("Eleven barges, a tugboat and 65 acres of land were swallowed in minutes.",
             ["barges ship", "swamp land aerial"]),
            ("The whirlpool pulled water in from the Gulf of Mexico, creating a temporary waterfall.",
             ["waterfall ocean", "water vortex"]),
            ("Miraculously, everyone survived. The worst injury was to a dog.",
             ["calm lake sunset", "rescue boat"]),
            ("Engineers later sealed the breach and the lake refilled, but the scars are still there.",
             ["calm water sunrise", "industrial pipes"]),
        ],
    },
    {
        "title": "A Single Wire That Nearly Ended the Cold War",
        "scenes": [
            ("In 1983, Soviet early-warning satellites reported five incoming US missiles.",
             ["satellite space", "military radar"]),
            ("The officer on duty, Stanislav Petrov, had seconds to decide whether to retaliate.",
             ["control room screens", "night command center"]),
            ("He judged it a false alarm, because real strikes would come in the hundreds, not five.",
             ["missile launch", "red alert screen"]),
            ("The system had mistaken sunlight glinting off high clouds for rocket launches.",
             ["sunlight clouds sky", "high altitude clouds"]),
            ("His decision that night may have prevented a nuclear war.",
             ["earth from space", "peaceful sunrise"]),
            ("He was never rewarded for it. At first, he was reprimanded for his paperwork.",
             ["empty night sky", "old office desk"]),
        ],
    },
    {
        "title": "The Island That Appeared Out of Nowhere",
        "scenes": [
            ("In 1963, a column of ash and steam rose from the sea near Iceland.",
             ["volcano eruption sea", "ash plume ocean"]),
            ("A brand new island was being born from an underwater volcanic eruption.",
             ["underwater volcano", "lava island"]),
            ("Scientists rushed there and named it Surtsey, the newest land on Earth.",
             ["volcanic island", "scientists expedition"]),
            ("Only carefully chosen life was allowed to colonise it, so it stays a natural lab.",
             ["seabird cliffs", "green island coast"]),
            ("It is still shrinking, and someday it will be gone.",
             ["waves rocky coast", "stormy sea"]),
            ("Today it hosts life found almost nowhere else on the planet.",
             ["puffin birds", "green island aerial"]),
        ],
    },
]

_GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
_GROQ_PREFERRED = [
    "llama-3.3-70b-versatile",
    "llama-3.1-70b-versatile",
    "llama3-70b-8192",
    "llama-3.1-8b-instant",
]


def _clean_script(data: dict) -> dict:
    scenes = []
    for s in data.get("scenes", []):
        text = str(s.get("text", "")).strip()
        if not text:
            continue
        kws = [str(k).strip() for k in s.get("keywords", []) if str(k).strip()]
        scenes.append({"text": text, "keywords": kws or ["cinematic", "abstract"]})
    if not scenes:
        raise ValueError("LLM returned no usable scenes")
    return {
        "title": str(data.get("title", "Untitled")).strip()[:100],
        "description": str(data.get("description", "")).strip(),
        "tags": [str(t).strip().lower() for t in data.get("tags", [])][:15],
        "scenes": scenes,
    }


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        text = text[start : end + 1]
    return json.loads(text)


def _groq_model(key: str) -> str | None:
    """Ask Groq which chat models exist, so we never hard-code a retired one."""
    try:
        resp = requests.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"}, timeout=30,
        )
        resp.raise_for_status()
        ids = [m.get("id", "") for m in resp.json().get("data", [])]
    except Exception:  # noqa: BLE001
        return None
    for pref in _GROQ_PREFERRED:
        if pref in ids:
            return pref
    for i in ids:
        if "llama" in i and "guard" not in i and "vision" not in i:
            return i
    return ids[0] if ids else None


def _via_groq(topic: str, key: str) -> dict:
    model = _groq_model(key) or _GROQ_PREFERRED[0]
    resp = requests.post(
        _GROQ_URL,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": PROMPT.format(topic=topic)}],
            "response_format": {"type": "json_object"},
            "temperature": 0.8,
        },
        timeout=90,
    )
    resp.raise_for_status()
    content = resp.json()["choices"][0]["message"]["content"]
    return _clean_script(_extract_json(content))


def _via_gemini(topic: str, key: str) -> dict:
    resp = requests.post(
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-2.0-flash:generateContent?key={key}",
        json={
            "contents": [{"parts": [{"text": PROMPT.format(topic=topic)}]}],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.8},
        },
        timeout=90,
    )
    resp.raise_for_status()
    content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
    return _clean_script(_extract_json(content))


_STOP = {
    "this", "that", "with", "from", "they", "them", "then", "have", "were", "when",
    "what", "into", "over", "been", "more", "than", "would", "could", "should",
    "there", "their", "about", "almost", "because", "which", "while", "after",
}


def _keywords_from(text: str) -> list[str]:
    """Rough b-roll terms pulled from a sentence (for arbitrary topics)."""
    words = [w for w in re.findall(r"[A-Za-z]{4,}", text.lower()) if w not in _STOP]
    words.sort(key=len, reverse=True)
    return words[:2] or ["cinematic"]


def _offline(topic: str) -> dict:
    """No-key fallback. Uses the topic bank, or turns a raw topic into a script."""
    entry = None
    if not topic:
        entry = random.choice(TOPIC_BANK)
    else:
        for cand in TOPIC_BANK:
            if topic.lower() in cand["title"].lower():
                entry = cand
                break

    if entry is None:
        facts = [
            f"Most people have heard of {topic}, but almost nobody knows how strange the real story is.",
            "It started with something small that should have been routine.",
            "Then one detail was missed, and the situation quickly slipped out of control.",
            "What happened next became the exact thing experts said could never happen.",
            f"And it changed how we think about {topic} forever.",
        ]
        title = topic.strip()[:70] or "An Extraordinary True Story"
    else:
        title = entry["title"]
        facts = entry["scenes"]

    scenes = []
    for item in facts:
        if isinstance(item, tuple):
            text, kws = item
        else:
            text, kws = item, _keywords_from(item)
        scenes.append({"text": text, "keywords": kws})
    return {
        "title": title,
        "description": f"{title} - the full story in under a minute.",
        "tags": ["documentary", "explained", "history", "mystery"],
        "scenes": scenes,
    }


def generate(cfg) -> dict:
    topic = (cfg.get("topic") or "").strip()
    if cfg.groq_key:
        try:
            script = _via_groq(topic or "pick an extraordinary true story", cfg.groq_key)
            print(f"[script] generated with Groq: {script['title']}")
            return script
        except Exception as exc:  # noqa: BLE001
            print(f"[script] Groq failed ({exc}); falling back")
    if cfg.gemini_key:
        try:
            script = _via_gemini(topic or "pick an extraordinary true story", cfg.gemini_key)
            print(f"[script] generated with Gemini: {script['title']}")
            return script
        except Exception as exc:  # noqa: BLE001
            print(f"[script] Gemini failed ({exc}); falling back")
    script = _offline(topic)
    print(f"[script] generated offline (no LLM key): {script['title']}")
    return script
