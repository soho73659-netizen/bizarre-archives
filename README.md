# Bizarre Archives — One-Click Shorts Factory

Turns one tap into a finished 30–50s vertical (1080×1920) micro-documentary:
AI script → AI narration (a different voice per story) → AI images → motion,
transitions, captioned dates/numbers, ducked music + SFX, seamless loop → final MP4
+ YouTube/Facebook title, description, tags and AI-disclosure copy.

100% free tools: **Google Gemini** (script) · **Edge-TTS** (voice) · **Pollinations / Cloudflare FLUX** (images) · **FFmpeg** (editing).

---

## What's in this folder

| File | Purpose |
|------|---------|
| `streamlit_app.py` | The one-click web app (this is the main file). |
| `config.py` | All settings (video size, volumes, colours…). |
| `core/` | The engine: topics, script, images, tts, captions, sfx, video assembly. |
| `requirements.txt` | Python packages. |
| `packages.txt` | System packages (FFmpeg + fonts). |
| `app.py` | Optional Gradio version (only usable on paid HF hardware). |

---

## Deploy free — Streamlit Community Cloud (permanent public link)

1. **Create a free GitHub account** → https://github.com/signup
2. **Create a new repository** (public) named `bizarre-archives`.
3. In the repo, click **Add file → Upload files**, then drag in **all the files and the `core` folder** from this project. Commit.
4. Go to **https://share.streamlit.io** → sign in with GitHub → **Create app**.
5. Pick your `bizarre-archives` repo, branch `main`, **main file path = `streamlit_app.py`**. Deploy.
6. When it opens, open the app's **⋮ menu → Settings → Secrets** and add:
   ```toml
   GEMINI_API_KEY = "AIza...your key..."
   ```
   Save. It reboots automatically.
7. Use it on any device: **① Write script → review → ② Render**.

### Free image-quality upgrade (optional but recommended)
Keyless images are low-resolution. Cloudflare Workers AI runs FLUX free
(~170 images/day, resets daily, no card). Add these as Secrets for better images:
```toml
IMAGE_BACKEND = "cloudflare"
CLOUDFLARE_ACCOUNT_ID = "..."
CLOUDFLARE_API_TOKEN = "..."
```

---

## Daily workflow
Open your app link → **① Write today's script** → skim/edit → **② Render** → download the MP4 →
copy the ready-made YouTube + Facebook copy. Topics rotate automatically and never repeat.

> Note: on the free tier the app sleeps after ~12h idle — the first visit just takes a few seconds to wake.
