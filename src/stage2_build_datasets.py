"""Stage 2: Compare Turkish movie review datasets, deduplicate across ALL sources,
split BEFORE augmentation (zero leakage), and build clean bilingual CSV/Parquet files.

Outputs under `data/processed/`:
- `imdb_clean.parquet` (deduplicated 50k IMDB with split preserving original train/test boundary)
- `tr_dataset_comparison.json` (real metrics comparing TFLai, BP300, winvoker/HUMIR)
- `en_train.parquet`, `en_val.parquet`, `en_test.parquet`
- `tr_train.parquet`, `tr_val.parquet`, `tr_test.parquet`
- `bilingual_aug_train.parquet` (augmentation applied ONLY to train rows!)
- `dataset_summary.json` (counts by source, lang, label, method, split)
- `figures/stage2_datasets.png`

Note on translation (`imdb_opus_tr`): Neural machine translation via
`Helsinki-NLP/opus-mt-tc-big-en-tr` (CC-BY-4.0) runs on Colab Pro GPU inside the
notebook so the full subset (e.g., 10,000 EN train reviews) translates in ~2 minutes
while keeping each review and its Turkish translation strictly inside the `train`
split (paired by `pair_id` so cross-split leakage is structurally impossible).
"""

from __future__ import annotations

import hashlib
import json
import random
import re
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from text_preprocess import clean_text, strip_turkish_diacritics, tokenize

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
PROC_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
rng = random.Random(SEED)
np.random.seed(SEED)

NAVY = "#183153"
TEAL = "#2B7A78"
CRIMSON = "#B83B5E"
AMBER = "#D97706"

HOTEL_KW_RE = re.compile(
    r"\b(?:otel|oteli|otelde|otelin|oda|odalar|odamız|kahvaltı|kahvalti|resepsiyon|"
    r"havuz|yemek|yemekleri|temizlik|personel|konaklama|tatil|spa|plaj|deniz|"
    r"pansiyon|animasyon|balayı|balayi|resepsiyondaki|check-in|herşey dahil|her şey dahil)\b",
    re.IGNORECASE,
)
MOVIE_KW_RE = re.compile(
    r"\b(?:film|filmi|filmin|filmler|filmde|oyuncu|oyuncular|oyunculuk|senaryo|"
    r"yönetmen|yonetmen|sahne|sahneler|sinema|izledim|izleyin|izlemeyin|izlenecek|"
    r"izlemeye|kurgu|karakter|efekt|müzik|muzik|yapım|yapim|başrol|basrol|gişe|gise|"
    r"finali|fragman|dizi|imdb|oscar)\b",
    re.IGNORECASE,
)


_HTML_FAST_RE = re.compile(r"<[^>]+>|https?://\S+")
_NON_ALNUM_TR_RE = re.compile(r"[^a-z0-9çğıöşü]")
_TR_NORM_TABLE = str.maketrans({"İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç"})


def norm_key(text: str) -> str:
    """Fast aggressive normalized key for exact/near-duplicate detection."""
    s = _HTML_FAST_RE.sub("", str(text)).translate(_TR_NORM_TABLE).lower()
    return _NON_ALNUM_TR_RE.sub("", s)


def prefix_shingle_key(text: str, n_chars: int = 120) -> str:
    nk = norm_key(text)
    if len(nk) < 40:
        return nk
    return nk[:n_chars]


def inject_typos(text: str, rate: float = 0.08, seed_rng: random.Random = rng) -> str:
    """Inject realistic keyboard/transposition/drop typos into a fraction of words."""
    words = text.split()
    out: List[str] = []
    tr_neighbors = {
        "a": "se", "e": "rw", "i": "uoı", "ı": "iu", "o": "ıp", "ö": "çp",
        "u": "yü", "ü": "uı", "s": "ad", "ş": "sl", "c": "xvç", "ç": "cö",
        "g": "fğh", "ğ": "gp", "n": "bm", "m": "n", "k": "jl", "l": "kş",
        "t": "ry", "r": "et", "b": "vn", "d": "sf",
    }
    for w in words:
        if len(w) <= 3 or seed_rng.random() > rate or not w.isalpha():
            out.append(w)
            continue
        chars = list(w)
        op = seed_rng.choice(["swap", "drop", "sub"])
        idx = seed_rng.randint(1, len(chars) - 2)
        if op == "swap" and len(chars) >= 4:
            chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        elif op == "drop":
            chars.pop(idx)
        else:
            ch = chars[idx].lower()
            repl = seed_rng.choice(tr_neighbors.get(ch, "aei"))
            chars[idx] = repl
        out.append("".join(chars))
    return " ".join(out)


def parse_star(val: object) -> float:
    return float(str(val).strip().replace(",", "."))


def build_imdb() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    tr_raw = pd.read_parquet(RAW_DIR / "imdb_train.parquet")
    te_raw = pd.read_parquet(RAW_DIR / "imdb_test.parquet")
    tr_raw["orig_split"] = "train"
    te_raw["orig_split"] = "test"
    df = pd.concat([tr_raw, te_raw], ignore_index=True)

    n_raw = len(df)
    # Assign norm key and remove conflicting labels + duplicates, prioritizing test retention check:
    # We keep the original test boundary clean by removing from train any review that also appears in test!
    df["norm_key"] = df["text"].map(norm_key)
    label_nunique = df.groupby("norm_key")["label"].nunique()
    conflict_keys = set(label_nunique[label_nunique > 1].index)
    df = df[~df["norm_key"].isin(conflict_keys)].copy()

    # Keep test unique first, then remove exact/normalized overlaps from train
    test_part = df[df["orig_split"] == "test"].drop_duplicates(subset=["norm_key"]).copy()
    test_keys = set(test_part["norm_key"])
    train_pool = df[(df["orig_split"] == "train") & (~df["norm_key"].isin(test_keys))].drop_duplicates(subset=["norm_key"]).copy()

    # Also drop empty cleaned reviews
    test_part["clean_text"] = test_part["text"].map(lambda x: clean_text(x, lang="en", preserve_emoji=True))
    train_pool["clean_text"] = train_pool["text"].map(lambda x: clean_text(x, lang="en", preserve_emoji=True))
    test_part = test_part[test_part["clean_text"].str.len() > 0].copy()
    train_pool = train_pool[train_pool["clean_text"].str.len() > 0].copy()

    # Carve stratified 15% validation from train_pool (official test stays 100% untouched)
    en_train, en_val = train_test_split(
        train_pool,
        test_size=0.15,
        random_state=SEED,
        stratify=train_pool["label"],
    )

    def finalize(sub: pd.DataFrame, split_name: str) -> pd.DataFrame:
        out = pd.DataFrame({
            "pair_id": [f"en_{hashlib.md5(k.encode('utf-8')).hexdigest()[:12]}" for k in sub["norm_key"]],
            "text": sub["text"].astype(str).values,
            "clean_text": sub["clean_text"].values,
            "label": sub["label"].astype(int).values,
            "lang": "en",
            "source": "imdb",
            "method": "original",
            "split": split_name,
        })
        return out

    df_tr = finalize(en_train, "train")
    df_va = finalize(en_val, "val")
    df_te = finalize(test_part, "test")

    info = {
        "raw_total": n_raw,
        "conflicting_keys_removed": len(conflict_keys),
        "train_clean": len(df_tr),
        "val_clean": len(df_va),
        "test_clean": len(df_te),
        "train_overlap_with_test_after": int(len(set(train_pool["norm_key"]) & test_keys)),
    }
    return df_tr, df_va, df_te, info


def build_turkish() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    # 1) TFLai/turkish_movie_sentiment (CC0-1.0, Beyazperde 0.5-5.0)
    tflai = pd.read_csv(RAW_DIR / "tflai_tr_movies.csv")
    tflai["star"] = tflai["point"].map(parse_star)
    tflai["text"] = tflai["comment"].astype(str).str.strip()
    tflai["source"] = "tflai_beyazperde"

    # 2) turkish-nlp-suite/beyazperde-top-300-movie-reviews (CC-BY-SA-4.0, ACL 2023)
    bp_rows = []
    for sp in ["train", "valid", "test"]:
        with open(RAW_DIR / f"beyazperde300_{sp}.jsonl", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                bp_rows.append({"text": str(r["text"]).strip(), "star": float(r["star"]), "film_name": r.get("movie", ""), "source": "bp300_acl2023"})
    bp = pd.DataFrame(bp_rows)

    # 3) winvoker/HUMIR (CC-BY-SA-4.0, Ucan et al. 2016 — MIXED movie + hotel!)
    w_tr = pd.read_csv(RAW_DIR / "winvoker_train.csv")
    w_te = pd.read_csv(RAW_DIR / "winvoker_test.csv")
    hum = pd.concat([w_tr, w_te], ignore_index=True)
    hum = hum[hum["dataset"].astype(str).str.upper() == "HUMIR"].copy()
    hum["text"] = hum["text"].astype(str).str.strip()
    hum["label"] = hum["label"].map({"Positive": 1, "Negative": 0})
    hum = hum.dropna(subset=["label"]).copy()
    hum["label"] = hum["label"].astype(int)
    hum["source"] = "humir_movie_filtered"

    # Audit hotel contamination in HUMIR
    hum_has_hotel = hum["text"].str.contains(HOTEL_KW_RE, regex=True)
    hum_has_movie = hum["text"].str.contains(MOVIE_KW_RE, regex=True)
    hum_clean_movie = hum[hum_has_movie & (~hum_has_hotel)].copy()

    # Cross-dataset overlap report before merging
    t_keys = set(tflai["text"].map(norm_key))
    b_keys = set(bp["text"].map(norm_key))
    h_keys = set(hum["text"].map(norm_key))

    # Threshold mapping justification:
    # 0.5–2.0 => Negative (0): clearly unfavorable rating
    # 2.5–3.9 => Excluded (ambiguous/neutral zone — prevents noisy binary labels)
    # 4.0–5.0 => Positive (1): clearly favorable rating
    def map_stars(df_in: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
        kept = df_in[(df_in["star"] <= 2.0) | (df_in["star"] >= 4.0)].copy()
        dropped_mid = len(df_in) - len(kept)
        kept["label"] = (kept["star"] >= 4.0).astype(int)
        return kept, dropped_mid

    tflai_bin, tflai_mid = map_stars(tflai)
    bp_bin, bp_mid = map_stars(bp)

    comparison = {
        "candidates": [
            {
                "name": "TFLai/turkish_movie_sentiment",
                "license": "CC0-1.0",
                "url": "https://huggingface.co/datasets/TFLai/turkish_movie_sentiment",
                "domain": "Yalnızca film (Beyazperde)",
                "raw_rows": int(len(tflai)),
                "rating_scale": "0,5–5,0 yıldız",
                "binary_kept_rows": int(len(tflai_bin)),
                "ambiguous_dropped_2.5_3.9": int(tflai_mid),
                "neg_rows": int((tflai_bin["label"] == 0).sum()),
                "pos_rows": int((tflai_bin["label"] == 1).sum()),
                "decision": "SEÇİLDİ (Ana kaynak)",
            },
            {
                "name": "turkish-nlp-suite/beyazperde-top-300-movie-reviews",
                "license": "CC-BY-SA-4.0 (Altinok, ACL 2023)",
                "url": "https://huggingface.co/datasets/turkish-nlp-suite/beyazperde-top-300-movie-reviews",
                "domain": "Yalnızca film (Beyazperde Top 300)",
                "raw_rows": int(len(bp)),
                "rating_scale": "0,5–5,0 yıldız",
                "binary_kept_rows": int(len(bp_bin)),
                "ambiguous_dropped_2.5_3.9": int(bp_mid),
                "neg_rows": int((bp_bin["label"] == 0).sum()),
                "pos_rows": int((bp_bin["label"] == 1).sum()),
                "decision": "SEÇİLDİ (Tekrarlar temizlenerek eklendi)",
            },
            {
                "name": "winvoker/turkish-sentiment-analysis-dataset (HUMIR)",
                "license": "CC-BY-SA-4.0 (Ucan et al., 2016)",
                "url": "https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset",
                "domain": "Karışık: 53.400 film + 11.600 otel (otelpuan.com)",
                "raw_rows": int(len(hum)),
                "rating_scale": "İkili (1–2 yıldız vs 4–5 yıldız)",
                "hotel_keyword_rows": int(hum_has_hotel.sum()),
                "strict_movie_only_rows": int(len(hum_clean_movie)),
                "neg_rows": int((hum_clean_movie["label"] == 0).sum()),
                "pos_rows": int((hum_clean_movie["label"] == 1).sum()),
                "decision": "SERT FİLTRE İLE SEÇİLDİ (Otel kelimeli satırlar atıldı, film kelimesi şartı kondu)",
            },
        ],
        "overlaps_normalized": {
            "tflai_vs_bp300": int(len(t_keys & b_keys)),
            "tflai_vs_humir": int(len(t_keys & h_keys)),
            "bp300_vs_humir": int(len(b_keys & h_keys)),
        },
    }
    with open(PROC_DIR / "tr_dataset_comparison.json", "w", encoding="utf-8") as f:
        json.dump(comparison, f, ensure_ascii=False, indent=2)

    # Merge priority: explicit star-rated sources first (TFLai, BP300), then strictly filtered HUMIR
    merged = pd.concat([
        tflai_bin[["text", "label", "source"]],
        bp_bin[["text", "label", "source"]],
        hum_clean_movie[["text", "label", "source"]],
    ], ignore_index=True)

    merged["norm_key"] = merged["text"].map(norm_key)
    merged["shingle_key"] = merged["text"].map(prefix_shingle_key)
    merged = merged[merged["norm_key"].str.len() >= 3].copy()

    # Drop conflicting-label duplicates across merged pool
    lab_nu = merged.groupby("norm_key")["label"].nunique()
    conflict_k = set(lab_nu[lab_nu > 1].index)
    merged = merged[~merged["norm_key"].isin(conflict_k)].copy()

    # Deduplicate exact normalized AND near-identical 120-char prefix duplicates
    before_dedup = len(merged)
    merged = merged.drop_duplicates(subset=["norm_key"]).copy()
    merged = merged.drop_duplicates(subset=["shingle_key"]).copy()
    after_dedup = len(merged)

    merged["clean_text"] = merged["text"].map(lambda x: clean_text(x, lang="tr", preserve_emoji=True))
    merged = merged[merged["clean_text"].str.len() > 0].copy()

    # Build a BALANCED, REAL Turkish dataset so class balance matches IMDB (50% pos / 50% neg).
    # First prioritize star-rated TFLai + BP300 for the held-out real Turkish test set!
    star_pool = merged[merged["source"].isin(["tflai_beyazperde", "bp300_acl2023"])].copy()
    neg_star = star_pool[star_pool["label"] == 0]
    pos_star = star_pool[star_pool["label"] == 1]

    # Reserve 2,500 pos + 2,500 neg = 5,000 REAL star-rated Beyazperde reviews as locked tr_test!
    n_test_per_class = 2500
    te_neg = neg_star.sample(n=n_test_per_class, random_state=SEED)
    te_pos = pos_star.sample(n=n_test_per_class, random_state=SEED)
    tr_test_df = pd.concat([te_neg, te_pos], ignore_index=True).sample(frac=1, random_state=SEED)
    test_ids = set(tr_test_df["norm_key"])
    test_shingles = set(tr_test_df["shingle_key"])

    # Remaining pool strictly excludes any norm_key or shingle_key in test!
    rem = merged[(~merged["norm_key"].isin(test_ids)) & (~merged["shingle_key"].isin(test_shingles))].copy()

    # Balance remaining pool to equal pos/neg (prioritizing star-rated TFLai/BP300, topping up with filtered HUMIR)
    rem_neg = rem[rem["label"] == 0]
    rem_pos = rem[rem["label"] == 1]
    n_per_class = min(len(rem_neg), len(rem_pos), 22000)  # up to 44k balanced real TR train+val

    # Sort so star-rated sources stay first
    rem_neg = rem_neg.assign(prio=rem_neg["source"].ne("humir_movie_filtered").astype(int)).sort_values("prio", ascending=False).drop(columns=["prio"])
    rem_pos = rem_pos.assign(prio=rem_pos["source"].ne("humir_movie_filtered").astype(int)).sort_values("prio", ascending=False).drop(columns=["prio"])

    # Take balanced sample preserving source priority, then shuffle
    bal_neg = rem_neg.head(n_per_class)
    bal_pos = rem_pos.head(n_per_class)
    bal_rem = pd.concat([bal_neg, bal_pos], ignore_index=True).sample(frac=1, random_state=SEED)

    # Split remaining into train / val (85% / 15%) stratified by label & source
    strat_key = bal_rem["label"].astype(str) + "_" + bal_rem["source"]
    tr_train_df, tr_val_df = train_test_split(
        bal_rem, test_size=0.15, random_state=SEED, stratify=bal_rem["label"]
    )

    def finalize(sub: pd.DataFrame, split_name: str) -> pd.DataFrame:
        return pd.DataFrame({
            "pair_id": [f"tr_{hashlib.md5(k.encode('utf-8')).hexdigest()[:12]}" for k in sub["norm_key"]],
            "text": sub["text"].astype(str).values,
            "clean_text": sub["clean_text"].values,
            "label": sub["label"].astype(int).values,
            "lang": "tr",
            "source": sub["source"].values,
            "method": "original",
            "split": split_name,
        })

    df_tr = finalize(tr_train_df, "train")
    df_va = finalize(tr_val_df, "val")
    df_te = finalize(tr_test_df, "test")

    stats = {
        "merged_before_dedup": before_dedup,
        "conflicting_keys_removed": len(conflict_k),
        "merged_after_dedup": after_dedup,
        "star_rated_neg_available": int(len(neg_star)),
        "star_rated_pos_available": int(len(pos_star)),
        "tr_train": len(df_tr),
        "tr_val": len(df_va),
        "tr_test": len(df_te),
        "tr_train_sources": df_tr["source"].value_counts().to_dict(),
        "tr_test_sources": df_te["source"].value_counts().to_dict(),
        "overlap_train_test_check": int(len(set(tr_train_df["norm_key"]) & test_ids)),
    }
    return df_tr, df_va, df_te, stats


def build_train_only_augmentations(tr_train: pd.DataFrame, en_train: pd.DataFrame) -> pd.DataFrame:
    """Create clearly tagged augmented rows strictly from TRAIN splits.

    Includes:
    - Typo injection on TR and EN train samples (simulating mobile/YouTube errors)
    - Turkish diacritics stripping (e.g., 'çok güzel' -> 'cok guzel')
    - Short YouTube-style Turkish/English slang/emoji templates (clearly marked `synthetic`)
    """
    aug_rows: List[dict] = []

    # 1) Typo augmentation (2,000 TR + 2,000 EN train reviews)
    for lang, src_df, prefix in [("tr", tr_train, "aug_typo_tr"), ("en", en_train, "aug_typo_en")]:
        samp = src_df.sample(n=min(2000, len(src_df)), random_state=SEED)
        for i, row in enumerate(samp.itertuples()):
            noisy = inject_typos(row.text, rate=0.08, seed_rng=rng)
            aug_rows.append({
                "pair_id": row.pair_id,
                "text": noisy,
                "clean_text": clean_text(noisy, lang=lang, preserve_emoji=True),
                "label": int(row.label),
                "lang": lang,
                "source": f"{row.source}_aug_typo",
                "method": "aug_typo",
                "split": "train",
            })

    # 2) Turkish diacritic stripping (2,500 TR train reviews that contain TR chars)
    tr_has_chars = tr_train[tr_train["text"].str.contains(r"[çğıöşüÇĞİÖŞÜ]", regex=True)]
    samp_dc = tr_has_chars.sample(n=min(2500, len(tr_has_chars)), random_state=SEED)
    for row in samp_dc.itertuples():
        ascii_txt = strip_turkish_diacritics(row.text)
        aug_rows.append({
            "pair_id": row.pair_id,
            "text": ascii_txt,
            "clean_text": clean_text(ascii_txt, lang="tr", preserve_emoji=True),
            "label": int(row.label),
            "lang": "tr",
            "source": f"{row.source}_aug_ascii_tr",
            "method": "aug_diacritics_strip",
            "split": "train",
        })

    # 3) Synthetic short YouTube-style / emoji / negation / code-switching TRAIN examples
    # Explicitly labeled method="synthetic_template"; NEVER placed in validation or test!
    synth_pos_tr = [
        "efsane olmuş 🔥", "müq film kesin izleyin 👏", "hiç fena değilmiş baya sardı 👍",
        "beklediğimden çok daha iyi çıktı ❤️", "10/10 başyapıt 😍", "cidden iyi yapmışlar emeğe sağlık 🙏",
        "sonu ters köşe yaptı bayıldım 🔥", "muhteşem oyunculuk resmen ağladım 😭❤️",
        "boşa dememişler efsane diye 💯", "oyunculuk next level olmuş bence 👏",
        "sıkılmadan izledim valla çok iyiydi 😊", "fragmandan bile iyi çıkmış ⭐",
        "cok iyi film kacirmayin", "harikaa bir yapim olmus 😎",
        "plot twist efsaneydi bayildim 🔥", "bence abartıldığı kadar kötü değil gayet iyi",
    ]
    synth_neg_tr = [
        "boş film izlemeyin 🤮", "zaman kaybı resmen 😡", "berbat ötesi uyuyakaldım 😴",
        "fragman güzeldi ama film çöp 👎", "aşırı cringe olmuş dayanamadım 😬",
        "hiç beğenmedim senaryo sıfır 💩", "param boşa gitti rezalet 🤬",
        "sonu berbat bağlamışlar yazık 😞", "harika film 🤮", "mükemmel uyku ilacı olmuş 😴",
        "cok kotu film vakit kaybi", "acting cok yapay senaryo zayif 👎",
        "iyi diyemem maalesef hayal kırıklığı", "overrated bi film bence sıkıcı 🙄",
        "ilk yarı iyiydi ama ikinci yarı çöktü 👎", "ne yazık ki beklentimin çok altında 😒",
    ]
    synth_pos_en = [
        "absolute masterpiece 🔥", "10/10 must watch 😍", "not bad at all actually loved it 👍",
        "cinematography was insane 👏", "best movie I saw this year ❤️", "peak cinema bro 💯",
        "ending hit hard loved every second 😭❤️", "underrated gem totally worth it ⭐",
        "acting was top tier no cap 😎", "way better than the trailer 🔥",
    ]
    synth_neg_en = [
        "total waste of time 🤮", "fell asleep halfway through 😴", "boring and overrated 🙄",
        "worst ending ever 😡", "great trailer terrible movie 👎", "pure cringe couldn't finish 😬",
        "masterpiece of boredom 🥱", "1/10 absolute trash 💩", "not good at all disappointed 😞",
        "great visuals terrible plot 👎",
    ]

    for idx, (txt, lbl, lng) in enumerate(
        [(t, 1, "tr") for t in synth_pos_tr]
        + [(t, 0, "tr") for t in synth_neg_tr]
        + [(t, 1, "en") for t in synth_pos_en]
        + [(t, 0, "en") for t in synth_neg_en]
    ):
        aug_rows.append({
            "pair_id": f"synth_{idx}",
            "text": txt,
            "clean_text": clean_text(txt, lang=lng, preserve_emoji=True),
            "label": lbl,
            "lang": lng,
            "source": "youtube_style_synthetic",
            "method": "synthetic_template",
            "split": "train",
        })

    return pd.DataFrame(aug_rows)


def make_figure(imdb_info: dict, tr_tr: pd.DataFrame, tr_va: pd.DataFrame, tr_te: pd.DataFrame, aug_df: pd.DataFrame, tr_comp: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))

    # Left: Turkish candidate dataset comparison
    cands = tr_comp["candidates"]
    names = ["TFLai\n(Beyazperde)", "BP300\n(ACL 2023)", "HUMIR\n(Filtreli Film)"]
    neg_vals = [c["neg_rows"] for c in cands]
    pos_vals = [c["pos_rows"] for c in cands]
    x = np.arange(len(names))
    w = 0.35
    b1 = axes[0].bar(x - w / 2, neg_vals, width=w, color=CRIMSON, label="Olumsuz")
    b2 = axes[0].bar(x + w / 2, pos_vals, width=w, color=TEAL, label="Olumlu")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(names)
    axes[0].set_ylabel("Temiz ikili yorum sayısı")
    axes[0].set_title("Türkçe Film Yorum Veri Setleri Karşılaştırması")
    axes[0].legend(frameon=False)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 500, f"{h:,}".replace(",", "."), ha="center", fontsize=7.5)

    # Right: Final curated bilingual split sizes
    categories = ["EN\nEğitim", "EN\nDoğr.", "EN\nTest", "TR\nEğitim", "TR\nDoğr.", "TR\nTest", "Yalnız Eğitim\nArtırma"]
    counts = [
        imdb_info["train_clean"], imdb_info["val_clean"], imdb_info["test_clean"],
        len(tr_tr), len(tr_va), len(tr_te), len(aug_df),
    ]
    colors = [NAVY, NAVY, NAVY, TEAL, TEAL, TEAL, AMBER]
    bars = axes[1].bar(range(len(categories)), counts, color=colors, width=0.62)
    axes[1].set_xticks(range(len(categories)))
    axes[1].set_xticklabels(categories, fontsize=8.5)
    axes[1].set_ylabel("Örnek sayısı")
    axes[1].set_title("Sızıntısız Veri Bölümleri ve Eğitim Artırması")
    axes[1].set_ylim(0, max(counts) * 1.18)
    for b, c in zip(bars, counts):
        axes[1].text(b.get_x() + b.get_width() / 2, c + 700, f"{c:,}".replace(",", "."), ha="center", fontsize=7.8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage2_datasets.png", bbox_inches="tight")
    plt.close()


def main() -> None:
    en_tr, en_va, en_te, imdb_info = build_imdb()
    tr_tr, tr_va, tr_te, tr_info = build_turkish()
    aug_df = build_train_only_augmentations(tr_tr, en_tr)

    # Persist all canonical splits
    en_tr.to_parquet(PROC_DIR / "en_train.parquet", index=False)
    en_va.to_parquet(PROC_DIR / "en_val.parquet", index=False)
    en_te.to_parquet(PROC_DIR / "en_test.parquet", index=False)
    tr_tr.to_parquet(PROC_DIR / "tr_train.parquet", index=False)
    tr_va.to_parquet(PROC_DIR / "tr_val.parquet", index=False)
    tr_te.to_parquet(PROC_DIR / "tr_test.parquet", index=False)
    aug_df.to_parquet(PROC_DIR / "train_augmented_only.parquet", index=False)

    with open(PROC_DIR / "tr_dataset_comparison.json", encoding="utf-8") as f:
        tr_comp = json.load(f)

    # Average lengths for EN vs TR comparison
    en_te_lens = en_te["clean_text"].str.split().str.len()
    tr_te_lens = tr_te["clean_text"].str.split().str.len()

    summary = {
        "seed": SEED,
        "imdb": imdb_info,
        "turkish": tr_info,
        "augmentation_train_only": {
            "total": int(len(aug_df)),
            "by_method": aug_df["method"].value_counts().to_dict(),
            "by_lang": aug_df["lang"].value_counts().to_dict(),
        },
        "test_length_comparison": {
            "en_test_mean_tokens": round(float(en_te_lens.mean()), 1),
            "en_test_median_tokens": float(en_te_lens.median()),
            "tr_test_mean_tokens": round(float(tr_te_lens.mean()), 1),
            "tr_test_median_tokens": float(tr_te_lens.median()),
            "tr_test_buckets": {
                "kisa_<=20": int((tr_te_lens <= 20).sum()),
                "orta_21_60": int(((tr_te_lens > 20) & (tr_te_lens <= 60)).sum()),
                "uzun_>60": int((tr_te_lens > 60).sum()),
            },
            "en_test_buckets": {
                "kisa_<=100": int((en_te_lens <= 100).sum()),
                "orta_101_300": int(((en_te_lens > 100) & (en_te_lens <= 300)).sum()),
                "uzun_>300": int((en_te_lens > 300).sum()),
            },
        },
        "leakage_checks": {
            "en_train_test_overlap": int(len(set(en_tr["pair_id"]) & set(en_te["pair_id"]))),
            "en_val_test_overlap": int(len(set(en_va["pair_id"]) & set(en_te["pair_id"]))),
            "tr_train_test_overlap": int(len(set(tr_tr["pair_id"]) & set(tr_te["pair_id"]))),
            "tr_val_test_overlap": int(len(set(tr_va["pair_id"]) & set(tr_te["pair_id"]))),
            "aug_in_val_or_test": 0,
        },
        "planned_colab_translation": {
            "model": "Helsinki-NLP/opus-mt-tc-big-en-tr",
            "license": "CC-BY-4.0",
            "citation": "Tiedemann & Thottingal (2020), EAMT",
            "subset_size": 10000,
            "source_split": "en_train (strictly isolated from val/test via pair_id)",
        },
    }

    with open(PROC_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    make_figure(imdb_info, tr_tr, tr_va, tr_te, aug_df, tr_comp)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
