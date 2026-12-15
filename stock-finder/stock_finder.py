"""Stock Finder — describe what you need, browse matching Pixabay media.

Paste a script line or shot description, hit Search, and get multiple matching
photos, illustrations and videos at once. Preview, then download what you like.

Run locally:  streamlit run stock_finder.py
Online (free): share.streamlit.io -> pick repo/branch -> main file stock-finder/stock_finder.py
"""
from __future__ import annotations

import io
import os
import zipfile

import requests
import streamlit as st

IMG_API = "https://pixabay.com/api/"
VID_API = "https://pixabay.com/api/videos/"

st.set_page_config(page_title="Stock Finder", page_icon="🔎", layout="wide")


# --- secrets / key ---------------------------------------------------------
def get_secret(name: str) -> str | None:
    try:
        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:  # noqa: BLE001 - no secrets file configured
        pass
    return os.environ.get(name)


# --- Pixabay calls ---------------------------------------------------------
@st.cache_data(show_spinner=False, ttl=1800)
def search_images(key: str, query: str, kind: str, per_page: int, orientation: str) -> list[dict]:
    params = {
        "key": key, "q": query, "image_type": kind, "per_page": per_page,
        "safesearch": "true", "order": "popular",
    }
    if orientation and orientation != "all":
        params["orientation"] = orientation
    r = requests.get(IMG_API, params=params, timeout=25)
    r.raise_for_status()
    return r.json().get("hits", [])


@st.cache_data(show_spinner=False, ttl=1800)
def search_videos(key: str, query: str, per_page: int) -> list[dict]:
    params = {"key": key, "q": query, "per_page": per_page,
              "safesearch": "true", "order": "popular"}
    r = requests.get(VID_API, params=params, timeout=25)
    r.raise_for_status()
    return r.json().get("hits", [])


@st.cache_data(show_spinner=False, max_entries=300)
def fetch_bytes(url: str) -> bytes:
    r = requests.get(url, timeout=90)
    r.raise_for_status()
    return r.content


def is_portrait_video(hit: dict) -> bool:
    """True when Pixabay's video sizes are taller than wide (9:16-ish)."""
    vids = hit.get("videos", {})
    for k in ("medium", "small", "large", "tiny"):
        d = vids.get(k) or {}
        w, h = d.get("width"), d.get("height")
        if w and h:
            return h > w
    return False


# --- optional AI keyword expansion ----------------------------------------
def ai_keywords(script: str, want: int = 3) -> list[str]:
    """Turn a long description into a few short stock-search phrases.

    Uses Groq then Gemini if a key is present; otherwise returns the raw text.
    """
    prompt = (
        "You convert a video description into short stock-media search phrases. "
        f"Output ONLY {want} phrases, one per line, no numbering, no quotes, "
        "each 2-5 words, concrete and visual.\n\nDescription:\n" + script
    )
    groq = get_secret("GROQ_API_KEY")
    if groq:
        try:
            r = requests.post(
                "https://api.groq.com/openai/v1/chat/completions",
                headers={"Authorization": f"Bearer {groq}"},
                json={"model": "llama-3.1-8b-instant",
                      "messages": [{"role": "user", "content": prompt}],
                      "temperature": 0.4},
                timeout=25,
            )
            if r.ok:
                lines = [l.strip(" -•\t") for l in r.json()["choices"][0]["message"]["content"].splitlines()]
                lines = [l for l in lines if l]
                if lines:
                    return lines[:want]
        except Exception:  # noqa: BLE001
            pass
    gem = get_secret("GEMINI_API_KEY")
    if gem:
        try:
            r = requests.post(
                "https://generativelanguage.googleapis.com/v1beta/models/"
                f"gemini-2.0-flash:generateContent?key={gem}",
                json={"contents": [{"parts": [{"text": prompt}]}]}, timeout=25,
            )
            if r.ok:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                lines = [l.strip(" -•\t") for l in text.splitlines() if l.strip()]
                if lines:
                    return lines[:want]
        except Exception:  # noqa: BLE001
            pass
    return [script]


# --- UI --------------------------------------------------------------------
st.title("🔎 Stock Finder")
st.caption("Describe the shot in plain words — get matching photos, illustrations and videos from Pixabay.")

with st.sidebar:
    st.header("Settings")
    key_in = get_secret("PIXABAY_API_KEY")
    if key_in:
        st.success("Pixabay key loaded ✓")
    else:
        key_in = st.text_input("Pixabay API key", type="password",
                               help="Free from pixabay.com/api/docs (paste once, stays in this session)")
    orientation = "vertical"
    st.caption("📱 Vertical (9:16) only — built for Shorts / Reels / TikTok.")
    per_page = st.slider("Results per type", 3, 30, 12)
    use_ai = st.checkbox("Use AI to turn my script into search phrases", value=True,
                         help="Uses Groq/Gemini if a key is set; otherwise the raw text is searched.")
    st.divider()
    with st.expander("How to host this free"):
        st.markdown(
            "1. Push this branch to GitHub.\n"
            "2. Go to **share.streamlit.io** → *New app*.\n"
            "3. Repo: yours · Branch: `stock-finder` · Main file: `stock-finder/stock_finder.py`.\n"
            "4. (Optional) App → *Settings → Secrets*: `PIXABAY_API_KEY = \"...\"`.\n\n"
            "Free forever on the Community Cloud, and it opens fine on a phone."
        )

script = st.text_area(
    "What do you need?",
    placeholder="e.g. A dark stormy sky over a calm lake at dusk, cinematic aerial view",
    height=110,
)

col_a, col_b, col_c = st.columns([1, 1, 4])
run = col_a.button("Search", type="primary", use_container_width=True)
clear = col_b.button("Clear", use_container_width=True)
if clear:
    st.cache_data.clear()
    st.rerun()


def render_images(hits: list[dict], label: str) -> None:
    if not hits:
        st.info(f"No {label} found. Try fewer, more concrete words.")
        return
    cols = st.columns(3)
    for i, h in enumerate(hits):
        with cols[i % 3]:
            st.image(h["webformatURL"], use_container_width=True)
            tags = ", ".join(h.get("tags", "").split(", ")[:4])
            st.caption(f"{tags} · by {h.get('user','?')} · {h.get('downloads',0)} dls")
            try:
                data = fetch_bytes(h["largeImageURL"])
                st.download_button(
                    "⬇ Download", data=data,
                    file_name=f"pixabay_{h['id']}.jpg", mime="image/jpeg",
                    key=f"dl_{label}_{h['id']}", use_container_width=True,
                )
            except Exception:  # noqa: BLE001
                st.link_button("⬇ Open image", h["largeImageURL"], use_container_width=True)

    # one-click bundle of everything on this tab
    if len(hits) > 1:
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for h in hits:
                try:
                    z.writestr(f"pixabay_{h['id']}.jpg", fetch_bytes(h["largeImageURL"]))
                except Exception:  # noqa: BLE001
                    continue
        st.download_button(
            f"📦 Download all {label} (.zip)", data=buf.getvalue(),
            file_name=f"{label}.zip", mime="application/zip", key=f"zip_{label}",
        )


def render_videos(hits: list[dict]) -> None:
    if not hits:
        st.info("No videos found. Try fewer, more concrete words.")
        return
    cols = st.columns(2)
    for i, h in enumerate(hits):
        with cols[i % 2]:
            vids = h.get("videos", {})
            preview = (vids.get("medium") or vids.get("small") or vids.get("tiny") or {}).get("url")
            if preview:
                st.video(preview)
            secs = h.get("duration", 0)
            st.caption(f"{h.get('tags','')[:70]} · {secs}s · {h.get('downloads',0)} dls")
            quality = st.radio("Quality", ["medium", "small", "large"], horizontal=True,
                               key=f"q_{h['id']}", label_visibility="collapsed")
            src = (vids.get(quality) or vids.get("medium") or {}).get("url")
            if src and st.button("Prepare download", key=f"prep_{h['id']}", use_container_width=True):
                st.session_state[f"vid_{h['id']}"] = fetch_bytes(src)
            if st.session_state.get(f"vid_{h['id']}"):
                st.download_button(
                    "⬇ Download MP4", data=st.session_state[f"vid_{h['id']}"],
                    file_name=f"pixabay_{h['id']}.mp4", mime="video/mp4",
                    key=f"vdl_{h['id']}", use_container_width=True,
                )


if run:
    if not key_in:
        st.error("Add your free Pixabay API key in the sidebar first.")
    elif not script.strip():
        st.warning("Describe what you need first.")
    else:
        queries = ai_keywords(script) if use_ai else [script]
        st.write(f"Searching for: {' · '.join(f'`{q}`' for q in queries)}")

        photos: dict[int, dict] = {}
        illus: dict[int, dict] = {}
        vids: dict[int, dict] = {}
        with st.spinner("Searching Pixabay…"):
            for q in queries:
                try:
                    for h in search_images(key_in, q, "photo", per_page, orientation):
                        photos[h["id"]] = h
                    for h in search_images(key_in, q, "illustration", per_page, orientation):
                        illus[h["id"]] = h
                    for h in search_videos(key_in, q, per_page):
                        vids[h["id"]] = h
                except requests.HTTPError as e:
                    st.error(f"Pixabay error: {e.response.status_code}. Check your key / quota.")
                    break

        # Pixabay can't filter videos by orientation, so keep only portrait ones
        portrait = {i: h for i, h in vids.items() if is_portrait_video(h)}
        if portrait:
            vids = portrait
        elif vids:
            st.info("No vertical videos for this search — showing other orientations.")

        t1, t2, t3 = st.tabs([f"📷 Photos ({len(photos)})",
                              f"🎨 Illustrations ({len(illus)})",
                              f"🎬 Videos ({len(vids)})"])
        with t1:
            render_images(list(photos.values()), "photos")
        with t2:
            render_images(list(illus.values()), "illustrations")
        with t3:
            render_videos(list(vids.values()))
