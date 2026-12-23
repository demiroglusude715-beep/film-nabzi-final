"""YouTube comment fetcher & sentiment aggregator for Film Nabzı (Stage 8).

Primary backend: `youtube-comment-downloader` (MIT License, no API key required).
Note on YouTube Terms of Service: Automated scraping without the official API
conflicts with YouTube Terms of Service Section 4. This module is used strictly
for academic demonstration and educational prototyping; production deployments
should switch to `youtube_data_api.py` (official YouTube Data API v3).

Supports:
- https://www.youtube.com/watch?v=VIDEO_ID
- https://youtu.be/VIDEO_ID
- https://www.youtube.com/shorts/VIDEO_ID
- Raw 11-character video IDs
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import parse_qs, urlparse

from text_preprocess import detect_language

VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
URL_IN_TEXT_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
SPAM_PATTERNS = [
    re.compile(r"\b(sub\s*4\s*sub|abone\s*ol(un|ursa)|kanal[ıi]ma\s*bak|çekiliş|cekilis|free\s*crypto|whatsapp|telegram)\b", re.IGNORECASE),
    re.compile(r"(.)\1{9,}"),
]

# Aspect keywords for optional Stage 8 P4 "Film Karnesi"
ASPECT_KEYWORDS: Dict[str, List[str]] = {
    "oyunculuk": [
        "oyunculuk", "oyuncu", "performans", "karakter", "cast", "başrol", "basrol",
        "acting", "actor", "actress", "performance", "role",
    ],
    "senaryo": [
        "senaryo", "hikaye", "kurgu", "diyalog", "olay", "sonu", "final",
        "script", "story", "plot", "writing", "dialogue", "ending", "pacing",
    ],
    "muzik": [
        "müzik", "muzik", "soundtrack", "şarkı", "sarki", "ses", "score",
        "music", "audio", "song", "composer",
    ],
    "gorsellik": [
        "görsel", "gorsel", "efekt", "sinematografi", "çekim", "cekim", "renk", "görüntü", "goruntu",
        "visual", "visuals", "cgi", "vfx", "cinematography", "effects", "camera", "lighting",
    ],
}


@dataclass
class YouTubeCommentRecord:
    cid: str
    text: str
    author: str
    votes: str
    published: str
    lang: str
    sentiment: str = ""
    pos_prob: float = 0.0
    is_spam: bool = False
    spam_reason: str = ""


def extract_video_id(url_or_id: str) -> str:
    """Parse watch, youtu.be, shorts, embed, or bare 11-char video ID."""
    raw = (url_or_id or "").strip()
    if not raw:
        raise ValueError("Boş YouTube bağlantısı girildi.")
    if VIDEO_ID_RE.match(raw):
        return raw
    if "://" not in raw:
        raw = "https://" + raw
    parsed = urlparse(raw)
    host = (parsed.hostname or "").lower()
    if host.startswith("www.") or host.startswith("m."):
        host = host.split(".", 1)[1]

    vid: Optional[str] = None
    if host == "youtu.be":
        vid = parsed.path.lstrip("/").split("/", 1)[0]
    elif host in {"youtube.com", "youtube-nocookie.com"}:
        if parsed.path == "/watch":
            vid = parse_qs(parsed.query).get("v", [None])[0]
        elif parsed.path.startswith("/shorts/") or parsed.path.startswith("/embed/") or parsed.path.startswith("/live/"):
            parts = [p for p in parsed.path.split("/") if p]
            if len(parts) >= 2:
                vid = parts[1]
    if not vid or not VIDEO_ID_RE.match(vid):
        raise ValueError(f"Geçersiz YouTube bağlantısı veya video kimliği: {url_or_id}")
    return vid


def classify_spam(text: str) -> tuple[bool, str]:
    """Filter empty, link-spam, promo-spam, and degenerate comments."""
    cleaned = (text or "").strip()
    if not cleaned:
        return True, "bos"
    if len(cleaned) < 3:
        return True, "cok_kisa"
    if URL_IN_TEXT_RE.search(cleaned):
        return True, "baglanti_spam"
    for pat in SPAM_PATTERNS:
        if pat.search(cleaned):
            return True, "reklam_veya_tekrar"
    alnum = sum(ch.isalnum() for ch in cleaned)
    if alnum == 0:
        return True, "sadece_sembol"
    return False, ""


def fetch_comments_keyless(
    url_or_id: str,
    limit: int = 200,
    sort_by: int = 0,  # 0: popular, 1: recent
    language: str = "en",
) -> Dict[str, Any]:
    """Fetch comments using `youtube-comment-downloader` without an API key."""
    try:
        from youtube_comment_downloader import YoutubeCommentDownloader
    except ImportError as exc:
        raise RuntimeError(
            "youtube-comment-downloader kurulu değil. `pip install youtube-comment-downloader` çalıştırın."
        ) from exc

    video_id = extract_video_id(url_or_id)
    downloader = YoutubeCommentDownloader()
    try:
        gen = downloader.get_comments_from_url(
            f"https://www.youtube.com/watch?v={video_id}",
            sort_by=sort_by,
            language=language,
        )
        raw_comments = list(islice(gen, limit))
    except Exception as exc:
        msg = str(exc).lower()
        if "disabled" in msg or "turned off" in msg:
            return {"ok": False, "error_type": "comments_disabled", "video_id": video_id, "message": "Bu videoda yorumlar kapatılmış.", "comments": []}
        if "unavailable" in msg or "private" in msg or "not exist" in msg:
            return {"ok": False, "error_type": "video_unavailable", "video_id": video_id, "message": "Video kullanılamıyor veya gizli.", "comments": []}
        if "429" in msg or "captcha" in msg or "consent" in msg or "blocked" in msg:
            return {"ok": False, "error_type": "rate_limited_or_blocked", "video_id": video_id, "message": "YouTube geçici engel/sınır uyguladı. Kayıtlı verileri veya resmi Data API v3 modülünü kullanın.", "comments": []}
        return {"ok": False, "error_type": "network_or_parser_error", "video_id": video_id, "message": f"Yorumlar alınamadı: {exc}", "comments": []}

    seen_norm = set()
    kept: List[YouTubeCommentRecord] = []
    removed_spam: List[Dict[str, str]] = []

    for c in raw_comments:
        text = str(c.get("text", "")).strip()
        is_spam, reason = classify_spam(text)
        norm = re.sub(r"\s+", " ", text.lower())
        if not is_spam and norm in seen_norm:
            is_spam, reason = True, "tekrar_yorum"
        seen_norm.add(norm)

        rec = YouTubeCommentRecord(
            cid=str(c.get("cid", "")),
            text=text,
            author=str(c.get("author", "")),
            votes=str(c.get("votes", "")),
            published=str(c.get("time", "")),
            lang=detect_language(text) if not is_spam else "unknown",
            is_spam=is_spam,
            spam_reason=reason,
        )
        if is_spam:
            removed_spam.append({"text": text[:120], "reason": reason})
        else:
            kept.append(rec)

    if not raw_comments:
        return {
            "ok": False,
            "error_type": "no_comments",
            "video_id": video_id,
            "message": "Yorum bulunamadı (yorumlar kapalı olabilir veya video yeni olabilir).",
            "comments": [],
        }

    return {
        "ok": True,
        "source": "youtube-comment-downloader (MIT)",
        "video_id": video_id,
        "url": f"https://www.youtube.com/watch?v={video_id}",
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_count": len(raw_comments),
        "clean_count": len(kept),
        "spam_count": len(removed_spam),
        "spam_breakdown": _count_field([r["reason"] for r in removed_spam]),
        "comments": [asdict(r) for r in kept],
    }


def summarize_sentiments(
    payload: Dict[str, Any],
    predict_fn: Callable[[str, str], float],
    uncertain_low: float = 0.40,
    uncertain_high: float = 0.60,
    min_aspect_comments: int = 5,
) -> Dict[str, Any]:
    """Attach predictions, ratios, language breakdown, and P4 Film Karnesi."""
    if not payload.get("ok"):
        return payload

    comments = payload["comments"]
    lang_counts: Dict[str, int] = {}
    sent_counts = {"olumlu": 0, "olumsuz": 0, "kararsiz": 0}
    aspect_probs: Dict[str, List[float]] = {k: [] for k in ASPECT_KEYWORDS}

    for rec in comments:
        p_pos = float(predict_fn(rec["text"], rec.get("lang", "auto")))
        rec["pos_prob"] = round(p_pos, 4)
        if p_pos >= uncertain_high:
            sent = "olumlu"
        elif p_pos <= uncertain_low:
            sent = "olumsuz"
        else:
            sent = "kararsiz"
        rec["sentiment"] = sent
        sent_counts[sent] += 1
        lang = rec.get("lang", "unknown")
        lang_counts[lang] = lang_counts.get(lang, 0) + 1

        lowered = rec["text"].lower()
        for aspect, kws in ASPECT_KEYWORDS.items():
            if any(kw in lowered for kw in kws):
                aspect_probs[aspect].append(p_pos)

    total = max(len(comments), 1)
    ratios = {k: round(v / total * 100, 1) for k, v in sent_counts.items()}
    if ratios["olumlu"] > ratios["olumsuz"] + 10:
        overall = "Genel duygu olumlu"
    elif ratios["olumsuz"] > ratios["olumlu"] + 10:
        overall = "Genel duygu olumsuz"
    else:
        overall = "Karışık / dengeli görüşler"

    # P4 Film Karnesi
    karne = {}
    for aspect, probs in aspect_probs.items():
        if len(probs) < min_aspect_comments:
            karne[aspect] = {"status": "yetersiz_veri", "count": len(probs), "pos_pct": None}
        else:
            pos_pct = round(sum(1 for p in probs if p >= uncertain_high) / len(probs) * 100, 1)
            neg_pct = round(sum(1 for p in probs if p <= uncertain_low) / len(probs) * 100, 1)
            karne[aspect] = {
                "status": "ok",
                "count": len(probs),
                "pos_pct": pos_pct,
                "neg_pct": neg_pct,
                "mean_prob": round(sum(probs) / len(probs), 3),
            }

    return {
        **payload,
        "thresholds": {"low": uncertain_low, "high": uncertain_high},
        "sentiment_counts": sent_counts,
        "sentiment_ratios_pct": ratios,
        "language_counts": lang_counts,
        "overall_label": overall,
        "film_karnesi": karne,
    }


def _count_field(values: List[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    return counts


def save_cached_snapshot(data: Dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    # Quick URL parsing unit check (no network required)
    tests = [
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "https://youtu.be/dQw4w9WgXcQ?t=12",
        "https://www.youtube.com/shorts/YoHD9XEInc0",
    ]
    for t in tests:
        print(t, "->", extract_video_id(t))
