"""Optional YouTube upload via the free YouTube Data API v3.

Needs a refresh token (see tools/get_youtube_token.py). If the google
libraries are missing, the caller should have already skipped this step.
"""
from __future__ import annotations

from pathlib import Path


def upload(video: Path, script: dict, cfg) -> str:
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    from googleapiclient.http import MediaFileUpload

    creds = Credentials(
        token=None,
        refresh_token=cfg.yt_refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=cfg.yt_client_id,
        client_secret=cfg.yt_client_secret,
        scopes=["https://www.googleapis.com/auth/youtube.upload"],
    )
    youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)

    body = {
        "snippet": {
            "title": script["title"][:100],
            "description": script["description"],
            "tags": script["tags"],
            "categoryId": "24",  # Entertainment
        },
        "status": {
            "privacyStatus": cfg.yt_privacy,
            "selfDeclaredMadeForKids": False,
        },
    }
    media = MediaFileUpload(str(video), chunksize=-1, resumable=True, mimetype="video/mp4")
    request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

    response = None
    while response is None:
        status, response = request.next_chunk()
        if status:
            print(f"[upload] {int(status.progress() * 100)}%")
    print(f"[upload] https://youtu.be/{response['id']}")
    return response["id"]
