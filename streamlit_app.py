"""
Bizarre Archives — one-click Shorts factory (Streamlit edition).

Stage 1: write today's script (rotating genre + narrator voice) -> you review/edit.
Stage 2: one tap renders the final 1080x1920 video + all posting copy.
"""
import os
import sys
import tempfile
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Bizarre Archives Agent", page_icon="🗂️", layout="centered")

# ---- 1. pull Streamlit "Secrets" into the environment BEFORE importing the core ---- #
_SECRET_KEYS = [
    "GEMINI_API_KEY", "GEMINI_MODEL", "CAPTION_FONT",
    "IMAGE_BACKEND", "POLLINATIONS_TOKEN", "HF_TOKEN", "HF_IMAGE_MODEL",
    "CLOUDFLARE_ACCOUNT_ID", "CLOUDFLARE_API_TOKEN",
]


def _load_secrets():
    for k in _SECRET_KEYS:
        try:
            v = st.secrets.get(k)
        except Exception:
            v = None
        if v and not os.environ.get(k):
            os.environ[k] = str(v)


_load_secrets()

# engine reads env vars at import time, so import only after secrets are applied
# Drop any cached 'engine' module first: Streamlit keeps imported modules in memory
# across reruns, so after a redeploy that only changed engine.py the OLD engine would
# otherwise stay loaded (stale signatures) until a manual reboot. This forces the
# freshly deployed engine.py to be re-imported on every rerun.
sys.modules.pop("engine", None)
from engine import (  # noqa: E402
    GEMINI_API_KEY, GENRES, PERSONAS, VOICES, record,
    list_episodes, delete_episode,
    write_script, run_episode, script_from_narration, BACKEND as IMAGE_BACKEND,
    probe_backend,
)

GENRE_OPTS = ["Auto (rotate)"] + [g["name"] for g in GENRES]
PERSONA_OPTS = ["Auto (rotate)"] + [p["name"] for p in PERSONAS]
VOICE_OPTS = VOICES

_IMAGE_ENGINE_LABELS = {
    "cloudflare": "⚡ FLUX (Cloudflare) — fast",
    "pollinations": "🐢 Pollinations — free, slower",
    "huggingface": "Hugging Face",
}

# Map an uploaded SFX file to one of the four roles the video uses, by keyword in its name.
_SFX_ROLE_KEYS = {
    "whoosh": ["whoosh", "swoosh", "swish", "transition", "sweep"],
    "thud": ["thud", "impact", "boom", "hit", "punch", "sting"],
    "riser": ["riser", "rise", "uptick", "buildup", "swell"],
    "paper": ["paper", "page", "rustle", "crumple"],
}


def _sfx_slot(filename: str):
    n = (filename or "").lower()
    for slot, keys in _SFX_ROLE_KEYS.items():
        if any(k in n for k in keys):
            return slot
    return None

_REVIEW_INSTRUCTIONS = """You are reviewing a short-form, vertical (9:16) historical micro-documentary
script for the channel "Bizarre Archives" (30-45 seconds, US/Western audience).
Give SPECIFIC, prioritized, actionable fixes.

Check, in this order:
1. HOOK - does the opening line grab attention in 3 seconds without spoiling the payoff?
2. PAYOFF - is the answer/twist stated EXPLICITLY before the loop line? Flag any line that
   teases a reveal ("revealed the shocking truth about...") without delivering it.
3. LENGTH - will the voiceover land in 30-45 seconds (~90-120 words)?
4. GRAMMAR & TTS - are dates/numbers written out in words for a narrator? Any awkward phrasing?
5. FACTS - any unsupported claims, wrong dates, invented details, or EXAGGERATED scale
   (too many gallons/millions, overblown destruction)?
6. IMAGE PROMPTS - exact count (10-12), STRICT chronological order, ONE consistent visual
   style/medium (all photorealistic - no mixing illustration/oil-painting/3D), one consistent
   color palette, period-accurate, no spoilers in frame 1?
7. HIGHLIGHTS - are they exact substrings of the voiceover?
Put the single most important fix first, then the rest. Quote the exact line you would change."""


def _review_bundle(ss) -> str:
    """Bundle the whole generated package + review prompt into one copyable text block."""
    def v(k):
        return ss[k] if k in ss else ""
    parts = [
        "=== BIZARRE ARCHIVES - EPISODE PACKAGE (for review) ===",
        f"Topic: {v('topic')}",
        f"Narrator voice: {v('voice')}",
        f"Voice direction: {v('voice_direction')}",
        "",
        "--- YouTube title ---", v("title"),
        "--- YouTube description ---", v("description"),
        "--- Facebook Reels description ---", v("facebook_description"),
        "--- Tags ---", v("tags"),
        "--- Voiceover script (what gets narrated) ---", v("voiceover_text"),
        "--- Image prompts (one per line, in story order) ---", v("image_prompts_text"),
        "--- Image sync phrases (one per image line — the narration words each image appears on) ---", v("image_triggers_text"),
        "--- Subtitle highlights ---", v("highlights_text"),
        "--- AI disclosure ---", v("ai_disclosure"),
        "",
        "=== REVIEW INSTRUCTIONS (for the reviewing AI) ===",
        _REVIEW_INSTRUCTIONS,
    ]
    return "\n".join(parts)

st.title("🗂️ Bizarre Archives — One-Click Shorts Factory")
st.caption(
    "Write the script, review it, then render the final 1080×1920 video with captions, "
    "music and SFX plus all your posting copy — free & automatic."
)

if "script" not in st.session_state:
    st.session_state.script = None

# ------------------------------------------------------------------ setup sidebar
with st.sidebar:
    st.header("Episode setup")
    st.caption(f"Image engine: {_IMAGE_ENGINE_LABELS.get(IMAGE_BACKEND, IMAGE_BACKEND)}")
    genre = st.selectbox("Sub-genre", GENRE_OPTS, index=0)
    persona = st.selectbox("Narrator persona", PERSONA_OPTS, index=0)
    custom_topic = st.text_input(
        "Force an exact topic (optional)",
        placeholder="e.g. the 1816 Year Without a Summer",
    )
    use_pasted = st.checkbox("I already have a voiceover script to paste")
    pasted_script = ""
    if use_pasted:
        pasted_script = st.text_area(
            "Paste your voiceover (timestamps & [direction] tags are fine — they get removed)",
            height=180,
            placeholder="[0:00 - 0:03 | HOOK]\nIn February 1980, an eight-year-old boy…",
        )
    key_in = st.text_input(
        "Gemini API key (only needed if you did NOT set it in Secrets)",
        type="password",
    )
    write_btn = st.button(
        "① Build the episode from my script" if use_pasted else "① Write today's script",
        type="primary",
    )
    st.divider()
    with st.expander("📚 Recent episodes (no-repeat memory)"):
        all_eps = list_episodes()
        if not all_eps:
            st.write("_No episodes yet._")
        else:
            st.caption("Newest first — tap 🗑️ to forget an episode so it can be reused.")
            for abs_idx, e in reversed(list(enumerate(all_eps))):
                c1, c2 = st.columns([6, 1])
                c1.write(f"**{e.get('genre', '?')}** — {e.get('topic', '?')} _({e.get('persona', '?')})_")
                if c2.button("🗑️", key=f"del_ep_{abs_idx}", help="Delete from memory"):
                    delete_episode(abs_idx)
                    st.rerun()
    st.divider()
    with st.expander("🧪 Test image engine"):
        st.caption(f"Active engine: {_IMAGE_ENGINE_LABELS.get(IMAGE_BACKEND, IMAGE_BACKEND)}")
        if st.button("Run a quick image test"):
            with st.spinner("Testing the image engine…"):
                ok, detail = probe_backend()
            (st.success if ok else st.error)(detail)

api_key = (key_in or "").strip() or GEMINI_API_KEY

# ------------------------------------------------------------------ stage 1
if write_btn:
    if not api_key:
        st.error(
            "No Gemini API key found. Paste one in the sidebar, or add `GEMINI_API_KEY` "
            "in this app's Settings → Secrets."
        )
    elif use_pasted and not pasted_script.strip():
        st.error(
            "Paste your voiceover script in the sidebar first, or uncheck "
            "‘I already have a voiceover script to paste’."
        )
    else:
        with st.spinner("Building the episode…"):
            try:
                if use_pasted:
                    s = script_from_narration(
                        pasted_script,
                        genre_choice=genre,
                        persona_choice=persona,
                        api_key=api_key,
                    )
                else:
                    s = write_script(
                        genre_choice=genre,
                        persona_choice=persona,
                        custom_topic=custom_topic or None,
                        api_key=api_key,
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Script writing failed: {exc}")
                st.stop()

        st.session_state.script = s
        st.session_state.topic = s.get("topic", "")
        st.session_state.voice_direction = s.get("voice_direction", "")
        st.session_state.voice = s.get("voice", VOICE_OPTS[0])
        st.session_state.title = s.get("title", "")
        st.session_state.description = s.get("description", "")
        st.session_state.facebook_description = s.get("facebook_description", "")
        st.session_state.tags = s.get("tags", "")
        st.session_state.voiceover_text = s.get("voiceover_text", "")
        st.session_state.image_prompts_text = "\n".join(s.get("image_prompts", []))
        st.session_state.image_triggers_text = "\n".join(s.get("image_triggers", []))
        st.session_state.highlights_text = ", ".join(s.get("subtitle_highlights", []))
        st.session_state.ai_disclosure = s.get("ai_disclosure", "")
        st.success("Script ready — review below, then hit render.")

# ------------------------------------------------------------------ stage 2
if st.session_state.script:
    st.subheader("📝 Review & edit the script")

    st.text_input("Topic", key="topic")
    st.text_input("Voice direction (reference only)", key="voice_direction")

    if st.session_state.get("voice") not in VOICE_OPTS:
        st.session_state.voice = VOICE_OPTS[0]
    st.selectbox("Narrator voice (Edge-TTS)", VOICE_OPTS, key="voice")

    st.text_input("[Step 1] YouTube Shorts title", key="title")
    st.text_area("[Step 2] YouTube description", key="description", height=110)
    st.text_area("[Step 3] Facebook Reels description", key="facebook_description", height=130)
    st.text_input("[Step 4] Video tags", key="tags")
    st.text_area("[Step 5] Voiceover script (what the narrator reads)", key="voiceover_text", height=170)
    st.text_area("[Step 6] Image prompts (one per line)", key="image_prompts_text", height=230)
    st.text_area(
        "[Step 6b] Image sync phrases (one per image line — change to that image when these "
        "words are spoken)", key="image_triggers_text", height=140,
    )
    st.caption(
        "Each line should be 3-8 words copied from the voiceover above. The video cuts to that "
        "image exactly when the narrator says them, so the picture matches what's being described "
        "(e.g. an image appears right as a name is spoken). Leave a line blank to keep that image "
        "on rough even timing."
    )
    st.text_input("[Step 7] Highlighted words / dates / numbers (comma-separated)", key="highlights_text")
    st.text_input("[Step 8] AI disclosure note", key="ai_disclosure")

    st.divider()
    st.subheader("📋 Copy or download the script (second opinion)")
    st.caption(
        "Hand this to any AI to check the script BEFORE you render. "
        "It bundles every deliverable plus ready-made review instructions at the end."
    )
    review_text = _review_bundle(st.session_state)
    st.download_button("⬇️ Download script (.txt)", review_text,
                       file_name="bizarre-archives-script.txt", mime="text/plain")
    st.code(review_text, language=None)
    st.caption("Tip: tap the copy icon in the top-right corner of the box above to copy everything at once.")

    st.divider()
    with st.expander("🖼️ Use your own images (e.g. Leonardo AI)", expanded=False):
        st.caption(
            "Generate the stills yourself (Leonardo AI, Midjourney, etc.), then upload them "
            "here and the app will skip AI image generation. Name them `01.jpg`, `02.jpg` … in "
            "story order so they play in the right sequence (2 or more)."
        )
        leo_prompts = "\n\n".join(
            p.strip() for p in st.session_state.get("image_prompts_text", "").splitlines() if p.strip()
        )
        st.download_button(
            "⬇️ Export image prompts (paste into Leonardo AI)",
            leo_prompts or "(no prompts yet — generate a script first)",
            file_name="leonardo-image-prompts.txt",
            mime="text/plain",
            help="Free route to the best stills: generate these in Leonardo AI (free daily "
                 "credits), then upload the results above.",
        )
        uploaded_images = st.file_uploader(
            "Upload images (optional)",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
    with st.expander("🎵 Music & SFX (use your own stock tracks)", expanded=False):
        st.caption(
            "Download royalty-free audio from any free library (YouTube Audio Library, Pixabay, "
            "Mixkit…) and upload it here. Leave empty to use the built-in music and sound effects."
        )
        _mc1, _mc2 = st.columns(2)
        include_music = _mc1.checkbox("Include background music", value=True, key="include_music")
        include_sfx = _mc2.checkbox("Include sound effects", value=True, key="include_sfx")
        st.caption(
            "Switch either off to render a **clean voice-only cut** (e.g. so you can add your own "
            "music and SFX later in an editor). When off, that bed is skipped even if you upload one."
        )
        bgm_file = st.file_uploader(
            "Background music — one track (optional)",
            type=["mp3", "wav", "ogg", "m4a", "aac", "flac"],
            accept_multiple_files=False,
        )
        sfx_files = st.file_uploader(
            "Sound effects — optional. Name each with its role: `whoosh`, `thud`, `riser` or "
            "`paper` (e.g. `whoosh.mp3`). Unmatched files are ignored.",
            type=["mp3", "wav", "ogg", "m4a", "aac", "flac"],
            accept_multiple_files=True,
        )
    render_btn = st.button("② Render video (one tap)", type="primary")

    if render_btn:
        script = {
            "topic": st.session_state.topic,
            "voice_direction": st.session_state.voice_direction,
            "voice": st.session_state.voice,
            "title": st.session_state.title,
            "description": st.session_state.description,
            "facebook_description": st.session_state.facebook_description,
            "tags": st.session_state.tags,
            "voiceover_text": st.session_state.voiceover_text,
            "image_prompts": [p.strip() for p in st.session_state.image_prompts_text.splitlines() if p.strip()],
            "image_triggers": [t.strip() for t in st.session_state.get("image_triggers_text", "").splitlines()],
            "subtitle_highlights": [h.strip() for h in st.session_state.highlights_text.split(",") if h.strip()],
            "ai_disclosure": st.session_state.ai_disclosure,
        }
        for k in ("rate", "pitch", "genre", "persona"):     # keep the chosen narrator's tone
            if isinstance(st.session_state.script, dict) and k in st.session_state.script:
                script[k] = st.session_state.script[k]

        manual_images = []
        if uploaded_images:
            tmp = Path(tempfile.mkdtemp(prefix="manual_imgs_"))
            for j, f in enumerate(sorted(uploaded_images, key=lambda u: u.name.lower()), 1):
                dest = tmp / f"{j:02d}{Path(f.name).suffix.lower()}"
                dest.write_bytes(f.getbuffer())
                manual_images.append(str(dest))

        bgm_path = None
        if bgm_file is not None:
            btmp = Path(tempfile.mkdtemp(prefix="bgm_"))
            bgm_path = str(btmp / ("bgm" + Path(bgm_file.name).suffix.lower()))
            Path(bgm_path).write_bytes(bgm_file.getbuffer())

        sfx_overrides = {}
        if sfx_files:
            stmp = Path(tempfile.mkdtemp(prefix="sfx_"))
            for f in sfx_files:
                slot = _sfx_slot(f.name)
                if slot and slot not in sfx_overrides:
                    dest = stmp / f"{slot}{Path(f.name).suffix.lower()}"
                    dest.write_bytes(f.getbuffer())
                    sfx_overrides[slot] = str(dest)

        if not script["voiceover_text"] or (not script["image_prompts"] and not manual_images):
            st.error("Need a voiceover script, plus either image prompts or uploaded images.")
        else:
            bar = st.progress(0.0, text="Starting…")
            logs = []

            def prog(frac, desc=""):
                bar.progress(min(max(float(frac), 0.0), 1.0), text=desc)

            def log(msg):
                logs.append(str(msg))

            try:
                with st.spinner("Rendering… this can take a few minutes (images + voice + video)."):
                    video_path, meta, cover_path = run_episode(
                        script, progress=prog, log=log, provided_images=manual_images,
                        bgm=bgm_path, sfx_overrides=sfx_overrides,
                        include_music=include_music, include_sfx=include_sfx,
                    )
            except Exception as exc:  # noqa: BLE001
                st.error(f"Render failed: {exc}")
                with st.expander("Render log"):
                    st.code("\n".join(logs[-80:]))
                st.stop()

            try:
                record(script.get("topic", ""), script.get("genre", ""), script.get("persona", ""))
            except Exception:
                pass

            bar.progress(1.0, text="Done.")
            st.success("Video ready!")
            st.video(video_path)
            with open(video_path, "rb") as fh:
                st.download_button(
                    "⬇️ Download video (MP4)",
                    fh.read(),
                    file_name=os.path.basename(video_path),
                    mime="video/mp4",
                )

            if cover_path and os.path.exists(cover_path):
                st.caption("Cover / thumbnail (the story's reveal beat)")
                st.image(cover_path, width=300)
                with open(cover_path, "rb") as fh:
                    st.download_button(
                        "⬇️ Download cover (JPG)",
                        fh.read(),
                        file_name=os.path.basename(cover_path),
                        mime="image/jpeg",
                    )

            st.subheader("📋 Posting copy")
            st.markdown(meta)
            with st.expander("Render log"):
                st.code("\n".join(logs[-80:]))
