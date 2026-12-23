"""Optional lightweight FastAPI proxy that ONLY fetches YouTube comments (Stage 9 fallback).

Sentiment inference always runs offline on-device via TensorFlow Lite (LiteRT).
This server is only needed if a mobile network blocks direct YouTube requests.
No API key is required for the default keyless backend; official YouTube Data API v3
can be enabled by setting `YOUTUBE_DATA_API_KEY` in the environment.

Run: `uvicorn server.youtube_api_server:app --host 0.0.0.0 --port 8000`
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from youtube_analyzer import fetch_comments_keyless
from youtube_data_api import fetch_comments_official_api

app = FastAPI(title="Film Nabzı YouTube Yorum Servisi", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", "official_api_configured": bool(os.environ.get("YOUTUBE_DATA_API_KEY"))}


@app.get("/comments")
def get_comments(
    url: str = Query(..., description="YouTube watch, youtu.be, shorts URL or video ID"),
    limit: int = Query(100, ge=5, le=300),
    use_official: bool = Query(False),
):
    try:
        if use_official:
            res = fetch_comments_official_api(url, max_results=limit)
        else:
            res = fetch_comments_keyless(url, limit=limit, sort_by=0, language="en")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    if not res.get("ok"):
        raise HTTPException(status_code=502, detail=res.get("message", "Yorumlar alınamadı."))
    return res
