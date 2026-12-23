"""Optional official YouTube Data API v3 comment fetcher module (Stage 8).

Never stores or hardcodes API keys. If a user later chooses to use the official
YouTube Data API v3 instead of the keyless prototype fetcher, pass an API key via
the `YOUTUBE_DATA_API_KEY` environment variable.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import requests

from text_preprocess import detect_language
from youtube_analyzer import classify_spam, extract_video_id


API_URL = "https://www.googleapis.com/youtube/v3/commentThreads"


def fetch_comments_official_api(
    url_or_id: str,
    max_results: int = 100,
    api_key: str | None = None,
) -> Dict[str, Any]:
    """Fetch top-level comments via official YouTube Data API v3.

    Raises RuntimeError if no API key is configured.
    """
    key = api_key or os.environ.get("YOUTUBE_DATA_API_KEY", "").strip()
    if not key:
        raise RuntimeError(
            "Resmi YouTube Data API v3 anahtarı tanımlı değil. "
            "Ortam değişkeni `YOUTUBE_DATA_API_KEY` ayarlanmalı veya anahtarsız "
            "`youtube_analyzer.fetch_comments_keyless` kullanılmalıdır."
        )

    video_id = extract_video_id(url_or_id)
    comments: List[Dict[str, Any]] = []
    page_token: str | None = None
    raw_count = 0
    spam_count = 0

    while len(comments) < max_results:
        batch = min(100, max_results - len(comments))
        params = {
            "part": "snippet",
            "videoId": video_id,
            "maxResults": batch,
            "order": "relevance",
            "textFormat": "plainText",
            "key": key,
        }
        if page_token:
            params["pageToken"] = page_token
        resp = requests.get(API_URL, params=params, timeout=15)
        if resp.status_code == 403:
            body = resp.json().get("error", {})
            reason = (body.get("errors") or [{}])[0].get("reason", "forbidden")
            if reason == "commentsDisabled":
                return {"ok": False, "error_type": "comments_disabled", "video_id": video_id, "message": "Bu videoda yorumlar kapatılmış.", "comments": []}
            return {"ok": False, "error_type": "api_forbidden", "video_id": video_id, "message": f"API erişimi reddedildi: {reason}", "comments": []}
        resp.raise_for_status()
        data = resp.json()
        for item in data.get("items", []):
            snip = item["snippet"]["topLevelComment"]["snippet"]
            text = snip.get("textDisplay", "").strip()
            raw_count += 1
            is_spam, spam_reason = classify_spam(text)
            if is_spam:
                spam_count += 1
                continue
            comments.append({
                "cid": item["id"],
                "text": text,
                "author": snip.get("authorDisplayName", ""),
                "votes": str(snip.get("likeCount", 0)),
                "published": snip.get("publishedAt", ""),
                "lang": detect_language(text),
                "is_spam": False,
                "spam_reason": "",
            })
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    return {
        "ok": True,
        "source": "YouTube Data API v3 (resmi)",
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_count": raw_count,
        "clean_count": len(comments),
        "spam_count": spam_count,
        "comments": comments,
    }
