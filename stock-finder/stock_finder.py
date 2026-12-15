"""Stock Finder — describe a shot, browse vertical Pixabay media, download what you like.

Paste a script line or shot description and it:
  * turns the text into a few short, Pixabay-legal search phrases (AI first, then a
    local keyword extractor as a guaranteed fallback),
  * searches photos, illustrations and videos at once (vertical / portrait only),
  * shows many results, lets you pick favourites and download them as a ZIP.

Run locally:  streamlit run stock_finder.py
"""
from __future__ import annotations

import io
import os
import re
import zipfile

import requests
import streamlit as st

IMG_API = "https://pixabay.com/api/"
VID_API = "https://pixabay.com/api/videos/"

# Pixabay rejects any q longer than this, which is why long scripts returned nothing
MAX_Q = 100

st.set_page_config(page_title="Stock Finder", page_icon="🔎", layout="wide")


# --- secrets / key ---------------------------------------------------------
def get_secret(name: str) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001 - no secrets file configured
        pass
    return os.environ.get(name)


# --- turning a long script into short search phrases -----------------------
STOP = {
    "a", "an", "the", "of", "with", "and", "or", "at", "on", "in", "to", "for",
    "is", "are", "was", "were", "be", "been", "by", "from", "into", "over",
    "under", "that", "this", "these", "those", "it", "its", "as", "but", "very",
    "then", "than", "so", "up", "out", "about", "while", "where", "when", "which",
}


def sanitize(q: str) -> str:
    """Collapse whitespace and hard-trim to Pixabay's 100-char limit."""
    return " ".join((q or "").split())[:MAX_Q].strip()


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[A-Za-z0-9]+", text.lower())
            if w not in STOP and len(w) > 2]


def local_queries(script: str, want: int = 3) -> list[str]:
    """Guaranteed offline fallback: split the script into clauses -> short phrases."""
    clauses = re.split(r"[,.;:!?()\n]|\band\b|\bwith\b|\bwhile\b|\bwhere\b", script)
    out: list[str] = []
    for c in clauses:
        ws = _words(c)
        if len(ws) >= 2:
            out.append(" ".join(ws[:6]))
    if not out:
        out = [" ".join(_words(script)[:8])]
    seen, uniq = set(), []
    for q in out:
        q = sanitize(q)
        if q and q not in seen:
            seen.add(q)
            uniq.append(q)
    return uniq[:want] or [sanitize(script)]


def ai_queries(script: str, want: int = 3) -> list[str]:
    """Ask an LLM for short visual phrases. Returns [] on any failure."""
    prompt = (
        f"Convert this video shot description into exactly {want} short stock-media "
        "search phrases. Reply with ONLY the phrases, one per line, each 2-5 words, "
        "concrete and visual, no quotes, no numbering, no explanation. "
        "Describe the main subject and setting only — never introduce people, "
        "brands or unrelated objects unless the description asks for them.\n\n"
        f"Description: {script}"
    )

    def parse(text: str) -> list[str]:
        lines = [re.sub(r"^[\-\*\d\.\)\s]+", "", l).strip() for l in text.splitlines()]
        return [sanitize(l) for l in lines if len(l) >= 3][:want]

    # --- Google Gemini ---
    gem = get_secret("GEMINI_API_KEY")
    if gem:
        for model in ("gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"):
            try:
                r = requests.post(
                    "https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{model}:generateContent?key={gem}",
                    json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=25,
                )
                if r.ok:
                    got = parse(r.json()["candidates"][0]["content"]["parts"][0]["text"])
                    if got:
                        return got
            except Exception:  # noqa: BLE001
                continue

    # --- Groq ---
    groq = get_secret("GROQ_API_KEY")
    if groq:
        for model in ("llama-3.3-70b-versatile", "llama-3.1-8b-instant"):
            try:
                r = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers={"Authorization": f"Bearer {groq}"},
                    json={"model": model, "temperature": 0.4,
                          "messages": [{"role": "user", "content": prompt}]},
                    timeout=25,
                )
                if r.ok:
                    got = parse(r.json()["choices"][0]["message"]["content"])
                    if got:
                        return got
            except Exception:  # noqa: BLE001
                continue
    return []


def build_queries(script: str, use_ai: bool, want: int = 3) -> list[str]:
    """Short Pixabay-safe phrases, AI when available, local always as fallback."""
    qs = ai_queries(script, want) if use_ai else []
    if not qs:
        qs = local_queries(script, want)
    return [sanitize(q) for q in qs if sanitize(q)] or [sanitize(script)]


# --- relevance: keep the on-topic hits, drop the noise ---------------------
# words that mean "a person is in the frame" — filtered out when a shot is empty
PEOPLE = ["person", "people", "man", "woman", "men", "women", "crowd", "human",
          "child", "children", "boy", "girl", "face", "portrait", "couple", "family"]

_EMPTY_CUES = ("empty", "no people", "nobody", "without people", "deserted",
               "abandoned", "uninhabited", "devoid of people")


def key_terms(script: str, limit: int = 12) -> list[str]:
    """Distinct meaningful words from the script, used to judge relevance."""
    seen, out = set(), []
    for w in _words(script):
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out[:limit]


def auto_excludes(script: str) -> list[str]:
    """If the shot is described as empty, drop people-tagged hits automatically."""
    s = script.lower()
    return list(PEOPLE) if any(c in s for c in _EMPTY_CUES) else []


def _tag_words(hit: dict) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", (hit.get("tags") or "").lower()))


def _term_matches(term: str, tagwords: set[str]) -> bool:
    """Loose match: exact word, or a shared 5-letter stem (alley ~ alleyway)."""
    if term in tagwords:
        return True
    if len(term) >= 5:
        head = term[:5]
        return any(len(w) >= 5 and w[:5] == head for w in tagwords)
    return False


def ranked(hits: dict, terms: list[str], excludes: list[str], level: str) -> list[dict]:
    """Drop excluded hits, score the rest by keyword overlap, most relevant first."""
    scored = []
    for h in hits.values():
        tags = (h.get("tags") or "").lower()
        if any(x in tags for x in excludes):
            continue
        words = _tag_words(h)
        score = sum(1 for t in terms if _term_matches(t, words))
        if level == "strict" and score < 2:
            continue
        if level == "balanced" and terms and score < 1:
            continue
        scored.append((score, h))
    scored.sort(key=lambda x: -x[0])
    return [h for _, h in scored]


# --- colour + scene helpers ------------------------------------------------
_COLOR_WORDS = {
    "grayscale": ["grayscale", "black and white", "black-and-white", "monochrome"],
    "black": ["black", "midnight"],
    "white": ["white", "snow", "pale"],
    "gray": ["gray", "grey", "mist", "fog"],
    "blue": ["blue", "twilight", "navy", "azure", "indigo", "dusk"],
    "orange": ["orange", "amber", "golden", "gold", "sunset", "sunrise", "warm"],
    "yellow": ["yellow"],
    "red": ["red", "crimson", "scarlet"],
    "green": ["green", "emerald"],
    "turquoise": ["turquoise", "teal", "cyan", "aqua"],
    "pink": ["pink", "rose"],
    "brown": ["brown", "sepia", "wooden", "rust"],
    "lilac": ["lilac", "purple", "violet"],
}


def auto_colors(script: str) -> str:
    """Pixabay colour filter guessed from the script (max two, grayscale wins).

    Colours are ordered by where their cue first appears in the script, so the
    dominant opening tones (e.g. "twilight blue ... warm amber") win over a
    colour mentioned only in passing (e.g. a "black iron lamp").
    """
    s = script.lower()
    hits: list[tuple[int, str]] = []
    for c, words in _COLOR_WORDS.items():
        where = min((s.find(w) for w in words if w in s), default=-1)
        if where >= 0:
            hits.append((where, c))
    out = [c for _, c in sorted(hits)]
    if "grayscale" in out:
        return "grayscale"
    return ",".join(out[:2])


def _clip(text: str, n: int = 80) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def split_scenes(text: str) -> list[str]:
    """Break a multi-scene script into per-shot chunks (blank lines, else sentences)."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n+", text) if b.strip()]
    if len(blocks) > 1:
        good = [b for b in blocks if len(_words(b)) >= 2]
        return good or blocks
    parts = [p.strip() for p in re.split(r"(?<=[.!?])\s+", text.strip())]
    parts = [p for p in parts if len(_words(p)) >= 4]
    return parts if len(parts) > 1 else [text.strip()]


def build_groups(script: str, use_ai: bool, scenes_on: bool) -> list[dict]:
    """One search group per scene: phrases, key words, exclusions and colours."""
    scenes = split_scenes(script) if scenes_on else [script.strip()]
    return [{
        "label": _clip(sc, 80),
        "queries": build_queries(sc, use_ai),
        "terms": key_terms(sc),
        "auto_excl": auto_excludes(sc),
        "colors": auto_colors(sc),
    } for sc in scenes]


# --- Pixabay calls ---------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=1800)
def search_images(key: str, query: str, kind: str, per_page: int, page: int,
                  order: str, min_height: int, colors: str = "") -> list[dict]:
    params = {
        "key": key, "q": sanitize(query), "image_type": kind,
        "orientation": "vertical", "per_page": per_page, "page": page,
        "safesearch": "true", "order": order,
    }
    if min_height:
        params["min_height"] = min_height
    if colors:
        params["colors"] = colors
    r = requests.get(IMG_API, params=params, timeout=25)
    r.raise_for_status()
    return r.json().get("hits", [])


@st.cache_data(show_spinner=False, ttl=1800)
def search_videos(key: str, query: str, per_page: int, page: int, order: str) -> list[dict]:
    params = {"key": key, "q": sanitize(query), "per_page": per_page,
              "page": page, "safesearch": "true", "order": order}
    r = requests.get(VID_API, params=params, timeout=25)
    r.raise_for_status()
    return r.json().get("hits", [])


@st.cache_data(show_spinner=False, max_entries=400)
def fetch_bytes(url: str) -> bytes:
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return r.content


def is_portrait_video(hit: dict) -> bool:
    for k in ("medium", "small", "large", "tiny"):
        d = hit.get("videos", {}).get(k) or {}
        w, h = d.get("width"), d.get("height")
        if w and h:
            return h > w
    return False


def get_size(hit: dict, quality: str) -> dict:
    v = hit.get("videos", {})
    return v.get(quality) or v.get("medium") or v.get("small") or v.get("tiny") or {}


# --- state -----------------------------------------------------------------
for k, v in {"groups": [], "page": 1, "searched": False, "make_zip": False}.items():
    st.session_state.setdefault(k, v)
st.session_state.setdefault("media_index", {})  # checkbox key -> pick info


# --- UI --------------------------------------------------------------------
st.title("🔎 Stock Finder")
st.caption("Describe the shot — get vertical photos, illustrations and videos from Pixabay.")

with st.sidebar:
    st.header("Settings")
    key_in = get_secret("PIXABAY_API_KEY")
    if key_in:
        st.success("Pixabay key loaded ✓")
    else:
        key_in = st.text_input("Pixabay API key", type="password",
                               help="Free from pixabay.com/api/docs")
    st.caption("📱 Vertical (9:16) only — built for Shorts / Reels / TikTok.")
    st.caption("⚡ Previews load low-res to stay fast. Click **View full quality** to "
               "see it big; downloads always use the highest resolution available.")

    per_type = st.slider("Results per search phrase", 5, 50, 15)
    order = st.selectbox("Sort by", ["popular", "latest"], index=0)
    min_res = st.selectbox("Min image height", ["any", "1080", "1440", "2160"], index=0)
    dur = st.selectbox("Video length", ["any", "under 5s", "5–15s", "over 15s"], index=0)
    show_landscape = st.checkbox("Also show wide videos", value=False,
                                 help="Portrait videos are rare; enable to top up the video tab.")
    scenes_on = st.checkbox("Search each scene separately", value=True,
                            help="A multi-line / multi-sentence script is searched scene by "
                                 "scene, so every beat gets its own b-roll.")
    match_colors = st.checkbox("Match the colours in my script", value=True,
                               help="Reads words like blue, amber, golden, black-and-white "
                                    "and uses Pixabay's colour filter.")
    use_ai = st.checkbox("Use AI to write search phrases", value=True,
                         help="Gemini/Groq if keyed; falls back to keyword extraction automatically.")
    rel = st.selectbox("Relevance filter", ["balanced", "strict", "off"], index=0,
                       help="balanced: drop hits matching none of the script's key words. "
                            "strict: keep only hits matching two or more. off: show everything.")
    exclude_in = st.text_input("Never show (comma-separated)", "",
                               help="e.g. people, text, logo. A shot described as "
                                    "'empty' / 'no people' auto-excludes people.")
    st.divider()
    with st.expander("How to host this free"):
        st.markdown(
            "1. Push this branch to GitHub.\n"
            "2. **share.streamlit.io** → *New app*.\n"
            "3. Branch `stock-finder` · Main file `stock-finder/stock_finder.py`.\n"
            "4. *Settings → Secrets*: `PIXABAY_API_KEY`, `GEMINI_API_KEY`.\n\n"
            "Free on the Community Cloud; opens fine on a phone."
        )

script = st.text_area(
    "What do you need?",
    placeholder="Quiet wide still photograph of a wet, empty cobblestone London alleyway at dusk, "
                "warm gaslight on damp brick walls, low twilight blue-and-amber tones.",
    height=120,
)

c1, c2, _ = st.columns([1, 1, 4])
if c1.button("Search", type="primary", use_container_width=True):
    if not key_in:
        st.error("Add your free Pixabay API key in the sidebar first.")
    elif not script.strip():
        st.warning("Describe what you need first.")
    else:
        with st.spinner("Writing search phrases…"):
            st.session_state.groups = build_groups(script, use_ai, scenes_on)
        st.session_state.page = 1
        st.session_state.searched = True
        st.session_state.make_zip = False
        st.session_state.media_index = {}
if c2.button("Clear", use_container_width=True):
    st.cache_data.clear()
    st.session_state.groups = []
    st.session_state.page = 1
    st.session_state.searched = False
    st.session_state.make_zip = False
    st.session_state.media_index = {}
    st.rerun()


def _toggle(key: str) -> None:
    st.session_state[key] = not st.session_state.get(key, False)


def mini_hit(hit: dict) -> dict:
    """Pixabay image hit -> grid item (light preview, highest-res download)."""
    return {
        "id": hit["id"],
        "preview": hit.get("webformatURL") or hit.get("previewURL"),
        "full": hit.get("largeImageURL") or hit.get("webformatURL"),
        "best": (hit.get("imageURL") or hit.get("fullHDURL")
                 or hit.get("largeImageURL") or hit.get("webformatURL")),
        "name": f"pixabay_{hit['id']}.jpg",
        "mime": "image/jpeg",
        "credit": f"{hit.get('user','?')} · Pixabay (photo)",
        "meta": f"{', '.join(hit.get('tags','').split(', ')[:4])} · "
                f"{hit.get('user','?')} · {hit.get('downloads',0)} dls",
    }


def vid_preview_url(hit: dict) -> str | None:
    """Clear-but-light stream (~360p) used for the on-page preview."""
    v = hit.get("videos", {})
    for q in ("small", "medium", "tiny", "large"):
        u = (v.get(q) or {}).get("url")
        if u:
            return u
    return None


def vid_best_url(hit: dict, quality: str) -> str:
    return (get_size(hit, quality) or {}).get("url") or (vid_preview_url(hit) or "")


def render_grid(items: list[dict], tag: str) -> None:
    if not items:
        st.info("Nothing here. Try fewer words, or search a simpler phrase like 'lake' or 'volcano'.")
        return
    cols = st.columns(3)
    for i, it in enumerate(items):
        with cols[i % 3]:
            # ~640px preview is clear but light; full quality loads on demand
            st.image(it["preview"], use_container_width=True)
            st.caption(it["meta"])
            key = f"pick_{tag}_{it['id']}"
            st.session_state.media_index[key] = {
                "name": it["name"], "url": it["best"],
                "mime": it["mime"], "credit": it["credit"]}
            st.checkbox("⭐ Pick", key=key)
            open_key = f"open_{tag}_{it['id']}"
            st.button(("🔽 Low-data preview" if st.session_state.get(open_key)
                       else "🔍 View full quality"),
                      key=f"btn_{open_key}", use_container_width=True,
                      on_click=_toggle, args=(open_key,))
            if st.session_state.get(open_key):
                st.image(it["full"], use_container_width=True)
            dl_key = f"dl_{tag}_{it['id']}"
            st.button("⬇ Download file", key=f"btn_{dl_key}", use_container_width=True,
                      on_click=_toggle, args=(dl_key,))
            if st.session_state.get(dl_key):
                try:
                    st.download_button(f"💾 Save {it['name']}", data=fetch_bytes(it["best"]),
                                       file_name=it["name"], mime=it["mime"],
                                       key=f"save_{dl_key}", use_container_width=True)
                except Exception:  # noqa: BLE001
                    st.warning("Couldn't fetch the file just now — try again.")


def render_videos(items: list[dict], tag: str) -> None:
    if not items:
        st.info("No videos matched. Try a simpler phrase, or enable “Also show wide videos”.")
        return
    cols = st.columns(2)
    for i, hit in enumerate(items):
        with cols[i % 2]:
            options = [q for q in ("large", "medium", "small", "tiny")
                       if (hit.get("videos", {}).get(q) or {}).get("url")]
            open_key = f"open_{tag}_{hit['id']}"
            full = st.session_state.get(open_key, False)
            # light stream by default; the full-quality stream only loads when asked
            src = (vid_best_url(hit, options[0]) if full and options
                   else vid_preview_url(hit))
            if src:
                st.video(src)
            quality = st.selectbox(
                "Download size", options or ["small"], index=0,
                key=f"q_{tag}_{hit['id']}",
                format_func=lambda q: f"download · {q} — "
                    f"{get_size(hit,q).get('width','?')}×{get_size(hit,q).get('height','?')}",
                label_visibility="collapsed",
            )
            size = get_size(hit, quality)
            st.caption(f"{hit.get('tags','')[:60]} · {hit.get('duration',0)}s · "
                       f"{hit.get('downloads',0)} dls"
                       f"{'  ·  wide' if not is_portrait_video(hit) else ''}")
            key = f"pick_{tag}_{hit['id']}"
            st.session_state.media_index[key] = {
                "name": f"pixabay_{hit['id']}.mp4", "url": size.get("url", ""),
                "mime": "video/mp4",
                "credit": f"{hit.get('user','?')} · Pixabay (video)"}
            st.checkbox("⭐ Pick", key=key)
            st.button(("🔽 Low-data preview" if full else "🔍 View full quality"),
                      key=f"btn_{open_key}", use_container_width=True,
                      on_click=_toggle, args=(open_key,))
            dl_key = f"dl_{tag}_{hit['id']}"
            st.button("⬇ Download file", key=f"btn_{dl_key}", use_container_width=True,
                      on_click=_toggle, args=(dl_key,),
                      disabled=not size.get("url"))
            if st.session_state.get(dl_key) and size.get("url"):
                try:
                    st.download_button(f"💾 Save pixabay_{hit['id']}.mp4",
                                       data=fetch_bytes(size["url"]),
                                       file_name=f"pixabay_{hit['id']}.mp4",
                                       mime="video/mp4", key=f"save_{dl_key}",
                                       use_container_width=True)
                except Exception:  # noqa: BLE001
                    st.warning("Couldn't fetch the file just now — try again.")


def search_all(queries: list[str], ui: dict, colors: str) -> tuple[dict, dict, dict]:
    """Run every phrase across pages; return (photos, illustrations, videos)."""
    photos: dict[int, dict] = {}
    illus: dict[int, dict] = {}
    vids: dict[int, dict] = {}
    for q in queries:
        for pg in range(1, ui["page"] + 1):
            for h in search_images(ui["key"], q, "photo", ui["per_type"], pg, ui["order"],
                                   ui["min_res"], colors):
                photos[h["id"]] = h
            for h in search_images(ui["key"], q, "illustration", ui["per_type"], pg,
                                   ui["order"], ui["min_res"], colors):
                illus[h["id"]] = h
            for h in search_videos(ui["key"], q, ui["per_type"], pg, ui["order"]):
                vids[h["id"]] = h
    # a colour filter that matched nothing shouldn't leave you with an empty page
    if colors and not (photos or illus or vids):
        return search_all(queries, ui, "")
    return photos, illus, vids


def render_group(idx: int, g: dict, ui: dict) -> None:
    """Search one scene and lay out its photos / illustrations / videos."""
    photos, illus, vids = search_all(g["queries"], ui, g["colors"])

    # videos: portrait first; optionally top up with wide ones
    portrait = {i: h for i, h in vids.items() if is_portrait_video(h)}
    if ui["landscape"]:
        wide = {i: h for i, h in vids.items() if not is_portrait_video(h)}
        vids = {**portrait, **wide}
    else:
        vids = portrait
        if not vids:
            st.caption("No vertical videos found — tick “Also show wide videos” to see more.")

    # duration filter (client-side; Pixabay has no API for it)
    if ui["dur"] != "any":
        def keep(h: dict) -> bool:
            d = h.get("duration", 0)
            return {"under 5s": d < 5, "5–15s": 5 <= d <= 15, "over 15s": d > 15}[ui["dur"]]
        vids = {i: h for i, h in vids.items() if keep(h)}

    # relevance: keyword overlap, most relevant first, drop the noise
    excludes = ui["excludes"] + g["auto_excl"]
    photos = ranked(photos, g["terms"], excludes, ui["rel"])
    illus = ranked(illus, g["terms"], excludes, ui["rel"])
    vids = ranked(vids, g["terms"], excludes, ui["rel"])

    t1, t2, t3 = st.tabs([f"📷 Photos ({len(photos)})",
                          f"🎨 Illustrations ({len(illus)})",
                          f"🎬 Videos ({len(vids)})"])
    with t1:
        render_grid([mini_hit(h) for h in photos], f"{idx}_photo")
    with t2:
        render_grid([mini_hit(h) for h in illus], f"{idx}_illus")
    with t3:
        render_videos(vids, f"{idx}_vid")


if st.session_state.searched and st.session_state.groups:
    groups = st.session_state.groups
    single = len(groups) == 1

    if single:
        st.markdown("**Search phrases** (edit and re-search if you like):")
        edited = st.text_area("phrases", value="\n".join(groups[0]["queries"]), height=90,
                              label_visibility="collapsed")
        rc1, rc2, _ = st.columns([1, 1, 4])
        if rc1.button("Re-search these", use_container_width=True):
            groups[0]["queries"] = [sanitize(l) for l in edited.splitlines() if sanitize(l)]
            st.session_state.groups = groups
            st.session_state.page = 1
            st.session_state.media_index = {}
            st.rerun()

    ui = {
        "key": key_in, "per_type": per_type, "order": order,
        "min_res": int(min_res) if min_res != "any" else 0,
        "dur": dur, "landscape": show_landscape, "rel": rel,
        "excludes": [e.strip().lower() for e in exclude_in.split(",") if e.strip()],
        "page": st.session_state.page,
    }

    with st.spinner(f"Searching Pixabay… (page 1–{st.session_state.page})"):
        for idx, g in enumerate(groups):
            if not match_colors:
                g = {**g, "colors": ""}
            if not single:
                st.markdown(f"#### 🎬 Scene {idx + 1} · {g['label']}")
            if g.get("colors"):
                st.caption(f"🎨 matching colours: {g['colors']}")
            if g["auto_excl"]:
                st.caption("🚫 auto-hiding people (the shot is described as empty)")
            try:
                render_group(idx, g, ui)
            except requests.HTTPError as e:
                code = e.response.status_code
                hint = (" Check your Pixabay key (invalid keys and over-long phrases both "
                        "return 400)." if code == 400 else " Check your key or quota.")
                st.error(f"Pixabay error {code}.{hint}")

    picked = [k for k in st.session_state.media_index if st.session_state.get(k)]

    b1, b2, _ = st.columns([1, 1, 4])
    if b1.button("🔁 Load more", use_container_width=True):
        st.session_state.page += 1
        st.rerun()
    with b2:
        if st.button(f"📦 Download {len(picked)} picks (.zip)", use_container_width=True,
                     disabled=not picked):
            st.session_state.make_zip = True
        if picked and st.session_state.make_zip:
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                for k in picked:
                    info = st.session_state.media_index[k]
                    try:
                        z.writestr(info["name"], fetch_bytes(info["url"]))
                    except Exception:  # noqa: BLE001
                        continue
            st.download_button("💾 Save ZIP", data=buf.getvalue(),
                               file_name="pixabay_picks.zip", mime="application/zip",
                               use_container_width=True)

    if picked:
        with st.expander(f"ℹ️ Credits for {len(picked)} picks"):
            for k in picked:
                st.write("· " + st.session_state.media_index[k]["credit"])
