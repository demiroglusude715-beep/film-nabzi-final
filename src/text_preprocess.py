"""Canonical bilingual (TR/EN) text preprocessing shared between Colab notebook and Flutter app.

Every transformation here MUST be mirrored character-for-character in
`mobile_app/lib/services/text_preprocessor.dart` so offline mobile predictions
match the trained Keras model exactly.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Dict, List, Tuple

# Turkish-aware case folding table: standard Python `.lower()` maps 'I' -> 'i'
# and 'İ' -> 'i\u0307' (combining dot above), corrupting Turkish tokens such as
# "IŞIK" -> "işık" vs "ışık" and "İYİ" -> "i\u0307yi\u0307".
_TR_UPPER_TO_LOWER = str.maketrans({
    "İ": "i",
    "I": "ı",
    "Ş": "ş",
    "Ğ": "ğ",
    "Ü": "ü",
    "Ö": "ö",
    "Ç": "ç",
})

# Keep a curated set of sentiment-bearing emojis as explicit word tokens so the
# Word/Embedding vocabulary never discards polarity flips caused by emojis
# (e.g., "Harika film 🤮" vs "Harika film 🔥").
EMOJI_TOKEN_MAP: Dict[str, str] = {
    "👍": " EMOJI_THUMBS_UP ",
    "👎": " EMOJI_THUMBS_DOWN ",
    "❤": " EMOJI_HEART ",
    "❤️": " EMOJI_HEART ",
    "😍": " EMOJI_HEART_EYES ",
    "🥰": " EMOJI_LOVE ",
    "🔥": " EMOJI_FIRE ",
    "💯": " EMOJI_HUNDRED ",
    "👏": " EMOJI_CLAP ",
    "⭐": " EMOJI_STAR ",
    "🌟": " EMOJI_STAR ",
    "🤩": " EMOJI_STAR_EYES ",
    "😊": " EMOJI_SMILE ",
    "😁": " EMOJI_GRIN ",
    "😀": " EMOJI_GRIN ",
    "😄": " EMOJI_SMILE ",
    "😎": " EMOJI_COOL ",
    "🙏": " EMOJI_PRAY ",
    "👌": " EMOJI_OK ",
    "🎉": " EMOJI_PARTY ",
    "🤣": " EMOJI_ROFL ",
    "😂": " EMOJI_LAUGH ",
    "😭": " EMOJI_SOB ",
    "😢": " EMOJI_CRY ",
    "😞": " EMOJI_DISAPPOINTED ",
    "😔": " EMOJI_SAD ",
    "😡": " EMOJI_ANGRY ",
    "🤬": " EMOJI_CURSE ",
    "🤮": " EMOJI_VOMIT ",
    "🤢": " EMOJI_NAUSEATED ",
    "💩": " EMOJI_POOP ",
    "😴": " EMOJI_SLEEP ",
    "🥱": " EMOJI_YAWN ",
    "😐": " EMOJI_NEUTRAL ",
    "😒": " EMOJI_UNAMUSED ",
    "🙄": " EMOJI_EYE_ROLL ",
    "🤡": " EMOJI_CLOWN ",
    "💀": " EMOJI_SKULL ",
    "🤦": " EMOJI_FACEPALM ",
    "🤷": " EMOJI_SHRUG ",
    "💔": " EMOJI_BROKEN_HEART ",
    "😤": " EMOJI_FRUSTRATED ",
    "😬": " EMOJI_CRINGE ",
    "🫠": " EMOJI_MELT ",
}

# ASCII emoticons commonly seen in Beyazperde / IMDB / YouTube comments.
EMOTICON_PATTERNS: List[Tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?<!\w)(?:[:;=][-']?[)D\]pP]+)(?!\w)"), " EMOJI_SMILE "),
    (re.compile(r"(?<!\w)(?:[:;=][-']?[(/\[]+)(?!\w)"), " EMOJI_SAD "),
    (re.compile(r"(?<!\w)<3(?!\w)"), " EMOJI_HEART "),
]

_HTML_BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_PUNCT_KEEP_RE = re.compile(r"([!?])")
# Keep ASCII letters, Turkish letters, digits, underscores (for EMOJI_* tokens),
# apostrophes (for English contractions / Turkish suffixes), and ! ?
_ALLOWED_RE = re.compile(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ_\s!?']")
_MULTI_SPACE_RE = re.compile(r"\s+")

TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
TR_STOP_HINTS = {
    "bir", "ve", "bu", "çok", "cok", "film", "filmi", "filmin", "güzel", "guzel",
    "kötü", "kotu", "ama", "değil", "degil", "hiç", "hic", "daha", "gibi", "ile",
    "için", "icin", "olan", "olmuş", "olmus", "bence", "gerçekten", "gercekten",
    "izledim", "izleyin", "izlemeyin", "zaman", "kadar", "sadece", "berbat",
    "harika", "mükemmel", "mukemmel", "fena", "sıkıcı", "sikici", "senaryo",
    "oyunculuk", "yönetmen", "yonetmen", "olan", "olarak", "de", "da", "mi",
    "mı", "mu", "mü", "ben", "sen", "biz", "yine", "bile", "en", "ne",
}
EN_STOP_HINTS = {
    "the", "and", "is", "was", "are", "were", "this", "that", "movie", "film",
    "with", "for", "not", "but", "you", "have", "from", "they", "it", "its",
    "very", "good", "bad", "great", "boring", "acting", "story", "watch",
    "would", "could", "there", "about", "what", "when", "who", "all", "one",
    "like", "just", "really", "best", "worst", "dont", "don't", "didn't",
}


def turkish_lower(text: str, lang: str = "auto") -> str:
    """Lowercase text while respecting Turkish I/ı and İ/i rules when appropriate.

    English words like "IMDB" or "I" should become "imdb" and "i" (NOT "ımdb"/"ı"),
    whereas Turkish words like "IŞIK" or "İYİ" should become "ışık" and "iyi".
    Always map 'İ' -> 'i' directly so Python never emits 'i\\u0307'.
    """
    if lang == "en":
        return text.replace("İ", "i").lower().replace("\u0307", "")
    if lang == "tr":
        return text.translate(_TR_UPPER_TO_LOWER).lower().replace("\u0307", "")
    detected = detect_language(text)
    if detected == "tr":
        return text.translate(_TR_UPPER_TO_LOWER).lower().replace("\u0307", "")
    return text.replace("İ", "i").lower().replace("\u0307", "")


def detect_language(text: str) -> str:
    """Lightweight deterministic language detector ('tr', 'en', or 'mixed').

    Used both during offline inference in Flutter and for YouTube language stats.
    """
    if not text or not text.strip():
        return "unknown"
    tr_char_count = sum(1 for ch in text if ch in TR_CHARS)
    # Tokenize conservatively using lowercase ASCII + Turkish letters
    simple_words = re.findall(r"[a-zçğıöşü']+", text.translate(_TR_UPPER_TO_LOWER).lower())
    if not simple_words:
        return "unknown"
    tr_hits = sum(1 for w in simple_words if w in TR_STOP_HINTS)
    en_hits = sum(1 for w in simple_words if w in EN_STOP_HINTS)

    # Strong Turkish character signal
    if tr_char_count >= 1 and tr_hits >= en_hits:
        if en_hits >= 2 and en_hits >= tr_hits * 0.6:
            return "mixed"
        return "tr"
    if tr_hits > 0 and en_hits > 0 and min(tr_hits, en_hits) >= 1 and abs(tr_hits - en_hits) <= 1:
        return "mixed"
    if tr_hits > en_hits:
        return "tr"
    if en_hits > tr_hits:
        return "en"
    if tr_char_count >= 1:
        return "tr"
    return "en"


def strip_html(text: str) -> str:
    """Remove HTML artifacts such as `<br />` and unescape HTML entities."""
    text = html.unescape(text)
    text = _HTML_BR_RE.sub(" ", text)
    text = _HTML_TAG_RE.sub(" ", text)
    return text


_EMOJI_KEYS_SORTED = sorted(EMOJI_TOKEN_MAP.keys(), key=len, reverse=True)
_EMOJI_REGEX = re.compile("|".join(re.escape(k) for k in _EMOJI_KEYS_SORTED))
_EMOJI_LOWER_MAP = {k: v.lower() for k, v in EMOJI_TOKEN_MAP.items()}


def replace_emojis_with_tokens(text: str) -> str:
    """Convert known sentiment emojis and ASCII emoticons into explicit lowercase ASCII tokens.

    Using a single compiled alternation regex (longest keys first) ensures
    variation-selector sequences like '❤️' match before base '❤' and runs ~30x faster
    on large corpora.
    """
    if not text.isascii():
        text = _EMOJI_REGEX.sub(lambda m: _EMOJI_LOWER_MAP[m.group(0)], text)
    if ":" in text or ";" in text or "=" in text or "<3" in text:
        for pattern, token in EMOTICON_PATTERNS:
            text = pattern.sub(token.lower(), text)
    return text


def clean_text(text: str, lang: str = "auto", preserve_emoji: bool = True) -> str:
    """Normalize raw movie/YouTube review text for vocabulary tokenization."""
    if text is None:
        return ""
    text = unicodedata.normalize("NFC", str(text))
    text = strip_html(text)
    text = _URL_RE.sub(" ", text)
    text = _MENTION_RE.sub(" ", text)
    # Apply language-aware case folding BEFORE emoji substitution so:
    # (1) Turkish İ/I rules apply cleanly,
    # (2) detect_language is never distracted by EMOJI_* placeholder tokens,
    # (3) emoji tokens remain identical ASCII lowercase in both TR and EN.
    text = turkish_lower(text, lang=lang)
    if preserve_emoji:
        text = replace_emojis_with_tokens(text)
    # Reduce extreme character stretching ("harikaaaa" -> "harikaa", "berbaaaaat" -> "berbaat")
    # while keeping legitimate double letters ("good", "see", "çok" unaffected).
    text = _REPEAT_CHAR_RE.sub(r"\1\1", text)
    # Separate ! and ? so intensity markers survive tokenization ("berbat!" -> "berbat !")
    text = _PUNCT_KEEP_RE.sub(r" \1 ", text)
    # Drop apostrophes inside contractions/suffixes carefully: keep token boundary clean
    text = _ALLOWED_RE.sub(" ", text)
    text = text.replace("'", "")
    text = _MULTI_SPACE_RE.sub(" ", text).strip()
    return text


def tokenize(text: str, lang: str = "auto", preserve_emoji: bool = True) -> List[str]:
    cleaned = clean_text(text, lang=lang, preserve_emoji=preserve_emoji)
    if not cleaned:
        return []
    return cleaned.split(" ")


def encode_tokens(
    tokens: List[str],
    word_index: Dict[str, int],
    max_len: int = 200,
    truncation: str = "post",
    padding: str = "post",
    oov_id: int = 1,
    pad_id: int = 0,
) -> List[int]:
    """Encode token list to fixed-length integer IDs.

    truncation:
      - 'post': keep the first `max_len` tokens (head truncation)
      - 'pre':  keep the last `max_len` tokens (tail truncation)
    padding:
      - 'post': pad zeros at the end (compatible with Masking/LSTM state slicing)
      - 'pre':  pad zeros at the beginning
    """
    ids = [word_index.get(tok, oov_id) for tok in tokens]
    if len(ids) > max_len:
        ids = ids[:max_len] if truncation == "post" else ids[-max_len:]
    pad_needed = max_len - len(ids)
    if pad_needed > 0:
        if padding == "post":
            ids = ids + [pad_id] * pad_needed
        else:
            ids = [pad_id] * pad_needed + ids
    return ids


def strip_turkish_diacritics(text: str) -> str:
    """ASCII-fold Turkish characters (used ONLY for augmentation & robustness tests)."""
    table = str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU")
    return text.translate(table)


if __name__ == "__main__":
    samples = [
        ("IŞIK harika ama senaryo hiç iyi değil <br /> 👍", "tr"),
        ("İYİ film değildi, zaman kaybı 😡", "tr"),
        ("I watched this movie on IMDB and loved it!!! <br /><br /> :)", "en"),
        ("Harika film 🤮", "tr"),
        ("Film efsaneydi ama ending biraz weak", "auto"),
    ]
    for s, l in samples:
        print(f"[{l} -> {detect_language(s)}] {s!r} => {tokenize(s, lang=l)}")
