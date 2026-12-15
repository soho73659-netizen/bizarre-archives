# Shorts Factory

Turn a topic (or nothing at all) into a finished **9:16 YouTube Short** — narrated, captioned, edited — automatically, using **only free tools**. Runs in the cloud, so you can start it from your phone.

```
topic ─► script ─► voiceover ─► b-roll ─► captions ─► MP4 ─► (optional) YouTube
          LLM       edge-tts    Pexels/    edge-tts     ffmpeg      Data API
         (free)     (free)     Pixabay/    timings      (free)     (free)
                                 Pillow
```

## Cost: $0

| Stage | Free tool | Key needed? |
|-------|-----------|-------------|
| Script | Groq or Google Gemini free tier; falls back to a built-in topic bank | optional |
| Voiceover | `edge-tts` (Microsoft neural voices) | no |
| B-roll | Pexels / Pixabay free APIs; falls back to generated backgrounds | optional |
| Captions | word timings from `edge-tts` (no Whisper model needed) | no |
| Assembly | `ffmpeg` | no |
| Music | drop a royalty-free file in `assets/music/` | optional |
| Upload | YouTube Data API v3 (~100 uploads/day, free) | optional |

Works with **zero keys**: it will pick a topic from the built-in bank, use free neural narration, and generate gradient backgrounds. Adding free keys makes it much better (real scripts + real footage).

---

## Option A — GitHub Actions (recommended, phone-friendly)

This needs no computer and no server. GitHub runs it for free.

1. **This folder already lives in your repo** at `shorts-factory/`. The workflow that runs it is at the repo root: [.github/workflows/generate.yml](../.github/workflows/generate.yml).
2. **Add your free keys** (optional but recommended): repo → **Settings → Secrets and variables → Actions → New repository secret**.
   | Secret | Where to get it (free) |
   |--------|------------------------|
   | `GROQ_API_KEY` | <https://console.groq.com/keys> — sign in, create key. No card. |
   | `PIXABAY_API_KEY` | <https://pixabay.com/api/docs/> — register, verify email, copy key. Powers real **video** b-roll + photos. |
   | `PEXELS_API_KEY` | <https://www.pexels.com/api/> — optional; Pexels has paused new key issuance, so Pixabay is the main one. |
3. **Run it from your phone:** open the repo in the **GitHub mobile app** → **Actions** → **Generate Short** → **Run workflow** (optionally type a topic) → **Run**.
4. When it finishes, download the video from the run's **Artifacts → short** (`short.mp4` + `short.json`), or let it upload straight to YouTube (below).

It also runs on a schedule (see `cron` in [.github/workflows/generate.yml](../.github/workflows/generate.yml)) — 100% hands-off.

### Auto-upload to YouTube (optional)

1. Get OAuth credentials: Google Cloud console → create a project → enable **YouTube Data API v3** → create an **OAuth client ID (Desktop app)** → copy the **client ID** and **client secret**.
2. Get a refresh token (works in a phone browser): open the **OAuth 2.0 Playground** (<https://developers.google.com/oauthplayground>) → gear icon → *Use your own OAuth credentials* → paste your client ID/secret → authorize the scope `https://www.googleapis.com/auth/youtube.upload` → exchange the code for tokens → copy the **refresh token**.
3. Add these repo secrets: `YT_CLIENT_ID`, `YT_CLIENT_SECRET`, `YT_REFRESH_TOKEN`, `YT_PRIVACY` (`private`/`unlisted`/`public`), and `UPLOAD_TO_YOUTUBE` = `1`.

> The API does **not** expose the "altered/synthetic content" disclosure toggle. Set it once per video in YouTube Studio, and keep it on the "No, it's not made for kids" setting.

---

## Option B — Google Colab (no GitHub setup)

1. Open [colab/Shorts_Factory.ipynb](colab/Shorts_Factory.ipynb) in Colab (works in the mobile browser).
2. Set `REPO_URL` to your repo, run the cells top to bottom.
3. The last cell plays the video and downloads it to your phone.

---

## Configuration

Copy `config.example.yml` → `config.yml` (or set env vars). All fields optional.

| Field | Meaning | Default |
|-------|---------|---------|
| `topic` | Leave empty to auto-pick | `""` |
| `voice` | Any `edge-tts` voice, e.g. `en-US-GuyNeural`, `en-US-BrianNeural` | `en-US-GuyNeural` |
| `rate` | Speaking speed, e.g. `+10%` | `+0%` |
| `scenes` | Target scene count for the LLM | `6` |
| `width` / `height` | Output size (keep 9:16) | `1080` / `1920` |
| `fps` | Frame rate | `30` |
| `captions_font` | Caption font name on the runner | `DejaVu Sans` |
| `music` | Built-in soundtrack on/off (auto-matched to script mood) | `true` |
| `music_dynamic` | Score shifts mood scene-by-scene vs. one steady bed | `true` |
| `music_volume` | Background music level (0–1) | `0.10` |
| `clip_len` | Seconds per visual cut (lower = faster cutting) | `2.6` |
| `sfx` | Generated transition/impact sound effects on/off | `true` |
| `sfx_volume` | SFX level (0–1) | `0.5` |

To list available voices: `edge-tts --list-voices`.

## Output

- `out/short.mp4` — the finished Short
- `out/short.json` — title, description, tags

Local run: `pip install -r requirements.txt && python main.py`

---

## Before you post (important)

- **YouTube's "inauthentic content" policy** (renamed from "repetitious content" on 2025-07-15) makes mass-produced, templated, low-variation videos **ineligible for monetization**. Use this as a *first draft*: give it an original angle, tighten the script, add one real check. Keep the AI-disclosure label on.
- **Footage rights:** only use public-domain or properly licensed media. The Pexels/Pixabay APIs are safe; don't scrape archival footage.
- **Quality:** the script and the b-roll choice decide whether people keep watching. Review before publishing.

## Limitations

- `edge-tts` needs internet and depends on Microsoft's service; it may occasionally change.
- With no media key the fallback is animated gradient backgrounds — add `PIXABAY_API_KEY` for real moving **video** b-roll (the biggest quality jump).
- Free-tier LLM rate limits apply; the pipeline falls back automatically if a call fails.
- Background music is generated on the fly (no downloads, license-free) and its **mood shifts scene by scene** to follow the story — see `pipeline/music.py`. Drop your own `.mp3` into `assets/music/` to override it.
