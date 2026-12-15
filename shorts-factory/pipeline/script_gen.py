"""Script generation.

Priority order:
  1. Groq free tier (GROQ_API_KEY)          - llama-3.3-70b, free, no card required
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
- 5 to 7 scenes. TOTAL narration 110-150 words (about 60-80 seconds spoken).
- Scene 1 MUST be a scroll-stopping hook (a surprising question or fact).
- Each scene is 1-2 spoken sentences of narration only.
- No emojis, no on-screen directions, no hashtags inside the narration.

Return STRICT JSON only, no markdown:
{{
  "title": "under 70 chars, curiosity-driven",
  "description": "2-3 sentence YouTube description",
  "tags": ["6-10 lowercase tags"],
  "scenes": [
    {{"text": "spoken narration for scene 1", "keywords": ["2-3 short b-roll search terms"]}}
  ]
}}"""

# A couple of ready-made topics so the pipeline works with zero keys / zero config.
TOPIC_BANK = [
    {
        "title": "The Lake That Swallowed 11 Barges",
        "facts": [
            "In 1980, a drilling rig on Louisiana's Lake Peigneur punched through into a salt mine 400 metres below.",
            "The lake drained like a bathtub, reversing the flow of the canal that fed it.",
            "Eleven barges, a tugboat and 65 acres of land were swallowed in minutes.",
            "The whirlpool pulled water in from the Gulf of Mexico, creating a temporary waterfall.",
            "Miraculously, everyone survived - the worst injury was on a dog.",
        ],
    },
    {
        "title": "A Single Wire That Nearly Ended the Cold War",
        "facts": [
            "In 1983, Soviet early-warning satellites reported five incoming US missiles.",
            "The officer on duty, Stanislav Petrov, had seconds to decide whether to retaliate.",
            "He judged it a false alarm - real strikes would come in the hundreds, not five.",
            "The system had mistaken sunlight glinting off high clouds for rocket launches.",
            "His decision that night may have prevented a nuclear war.",
        ],
    },
    {
        "title": "The Island That Appeared Out of Nowhere",
        "facts": [
            "In 1963, a column of ash and steam rose from the sea near Iceland.",
            "A brand new island was being born from an underwater volcanic eruption.",
            "Scientists rushed there, calling it Surtsey - the newest land on Earth.",
            "Only carefully chosen life was allowed to colonise it, so it stays a natural lab.",
            "It is still shrinking, and someday it will be gone.",
        ],
    },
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


def _via_groq(topic: str, key: str) -> dict:
    resp = requests.post(
        "https://api.groq.com/openai/v1/chat/completions",
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "model": "llama-3.3-70b-versatile",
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


def _offline(topic: str) -> dict:
    """No-key fallback. Uses the topic bank, or turns a raw topic into a simple script."""
    entry = None
    if not topic:
        entry = random.choice(TOPIC_BANK)
    else:
        for cand in TOPIC_BANK:
            if topic.lower() in cand["title"].lower():
                entry = cand
                break

    if entry is None:
        # Generic but coherent structure built around the given topic.
        facts = [
            f"Most people have heard of {topic}, but almost nobody knows how strange the real story is.",
            f"It started with something small that should have been routine.",
            "Then one detail was missed, and the situation quickly slipped out of control.",
            "What happened next became the exact thing experts said could never happen.",
            f"And it changed how we think about {topic} forever.",
        ]
        title = topic.strip()[:70]
    else:
        title = entry["title"]
        facts = entry["facts"]

    scenes = [{"text": f, "keywords": ["cinematic aerial", "abstract texture"]} for f in facts]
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
