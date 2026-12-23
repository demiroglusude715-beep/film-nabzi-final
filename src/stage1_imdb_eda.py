"""Stage 1: Exploratory Data Analysis of the raw 50,000-review IMDB dataset.

Produces real computed statistics (JSON) and publication-ready Turkish figures
saved under `figures/` and `data/processed/stage1_imdb_stats.json`.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from text_preprocess import clean_text, tokenize

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Clean academic palette: deep navy, slate teal, muted crimson, amber
NAVY = "#183153"
TEAL = "#2B7A78"
CRIMSON = "#B83B5E"
AMBER = "#D97706"
GRAY = "#64748B"

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})

HTML_TAG_RE = re.compile(r"<[^>]+>")
BR_RE = re.compile(r"<\s*br\s*/?\s*>", re.IGNORECASE)


def main() -> None:
    train_df = pd.read_parquet(RAW_DIR / "imdb_train.parquet")
    test_df = pd.read_parquet(RAW_DIR / "imdb_test.parquet")
    train_df["orig_split"] = "train"
    test_df["orig_split"] = "test"
    df = pd.concat([train_df, test_df], ignore_index=True)

    # Exact raw statistics
    n_total = len(df)
    n_missing = int(df["text"].isna().sum() + df["label"].isna().sum())
    n_empty = int((df["text"].astype(str).str.strip() == "").sum())
    exact_dups_total = int(df.duplicated(subset=["text"]).sum())
    exact_dups_train = int(train_df.duplicated(subset=["text"]).sum())
    exact_dups_test = int(test_df.duplicated(subset=["text"]).sum())
    train_texts = set(train_df["text"].astype(str))
    test_texts = set(test_df["text"].astype(str))
    cross_split_dups = len(train_texts & test_texts)

    # HTML artifact audit
    has_br = df["text"].str.contains(BR_RE, regex=True)
    has_any_html = df["text"].str.contains(HTML_TAG_RE, regex=True)
    has_html_entity = df["text"].str.contains(r"&[a-zA-Z0-9#]+;", regex=True)
    br_count_total = int(df["text"].str.findall(BR_RE).str.len().sum())

    # Label conflicts among duplicates
    label_nunique = df.groupby("text")["label"].nunique()
    conflicting_texts = int((label_nunique > 1).sum())

    # Cleaned token lengths (after HTML removal & canonical tokenizer)
    raw_word_lens = df["text"].str.split().str.len().to_numpy()
    clean_tokens_series = df["text"].map(lambda x: tokenize(x, lang="en", preserve_emoji=True))
    clean_word_lens = clean_tokens_series.str.len().to_numpy()

    def pct_stats(arr: np.ndarray) -> dict:
        return {
            "min": int(np.min(arr)),
            "p5": float(np.percentile(arr, 5)),
            "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)),
            "mean": float(np.mean(arr)),
            "std": float(np.std(arr)),
            "p75": float(np.percentile(arr, 75)),
            "p90": float(np.percentile(arr, 90)),
            "p95": float(np.percentile(arr, 95)),
            "p99": float(np.percentile(arr, 99)),
            "max": int(np.max(arr)),
        }

    # Truncation rates for candidate LSTM max_len values
    truncation_rates = {
        str(L): round(float((clean_word_lens > L).mean() * 100), 2)
        for L in [50, 100, 200, 300, 500]
    }

    # Length distribution by class
    pos_lens = clean_word_lens[df["label"].to_numpy() == 1]
    neg_lens = clean_word_lens[df["label"].to_numpy() == 0]

    # Save deduplicated check stats
    df["clean_text"] = clean_tokens_series.str.join(" ")
    clean_dups_total = int(df.duplicated(subset=["clean_text"]).sum())

    # Bucket counts matching Stage 5
    buckets = {
        "kisa_<=100": int((clean_word_lens <= 100).sum()),
        "orta_101_300": int(((clean_word_lens > 100) & (clean_word_lens <= 300)).sum()),
        "uzun_>300": int((clean_word_lens > 300).sum()),
    }

    stats = {
        "source": "stanfordnlp/imdb (Maas et al., 2011)",
        "total_rows": n_total,
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "class_counts_total": {
            "negatif_0": int((df["label"] == 0).sum()),
            "pozitif_1": int((df["label"] == 1).sum()),
        },
        "class_counts_train": {
            "negatif_0": int((train_df["label"] == 0).sum()),
            "pozitif_1": int((train_df["label"] == 1).sum()),
        },
        "class_counts_test": {
            "negatif_0": int((test_df["label"] == 0).sum()),
            "pozitif_1": int((test_df["label"] == 1).sum()),
        },
        "missing_values": n_missing,
        "empty_texts": n_empty,
        "exact_duplicates_total": exact_dups_total,
        "exact_duplicates_train": exact_dups_train,
        "exact_duplicates_test": exact_dups_test,
        "cross_split_exact_overlaps": cross_split_dups,
        "clean_text_duplicates_total": clean_dups_total,
        "conflicting_duplicate_labels": conflicting_texts,
        "html_br_review_count": int(has_br.sum()),
        "html_br_review_pct": round(float(has_br.mean() * 100), 2),
        "html_br_tag_occurrences": br_count_total,
        "html_any_tag_review_count": int(has_any_html.sum()),
        "html_any_tag_review_pct": round(float(has_any_html.mean() * 100), 2),
        "html_entity_review_count": int(has_html_entity.sum()),
        "raw_word_length_stats": pct_stats(raw_word_lens),
        "clean_token_length_stats": pct_stats(clean_word_lens),
        "clean_pos_mean": round(float(pos_lens.mean()), 2),
        "clean_pos_median": float(np.median(pos_lens)),
        "clean_neg_mean": round(float(neg_lens.mean()), 2),
        "clean_neg_median": float(np.median(neg_lens)),
        "truncation_rate_pct": truncation_rates,
        "length_buckets": buckets,
        "html_example_snippet": df.loc[has_br, "text"].iloc[0][:280],
    }

    with open(PROC_DIR / "stage1_imdb_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    # Figure 1: Class distribution + Data quality issues
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    labels = ["Eğitim - Olumsuz", "Eğitim - Olumlu", "Test - Olumsuz", "Test - Olumlu"]
    vals = [
        stats["class_counts_train"]["negatif_0"],
        stats["class_counts_train"]["pozitif_1"],
        stats["class_counts_test"]["negatif_0"],
        stats["class_counts_test"]["pozitif_1"],
    ]
    colors = [CRIMSON, TEAL, CRIMSON, TEAL]
    bars = axes[0].bar(range(4), vals, color=colors, width=0.62, edgecolor="white")
    axes[0].set_xticks(range(4))
    axes[0].set_xticklabels(["Eğitim\nOlumsuz", "Eğitim\nOlumlu", "Test\nOlumsuz", "Test\nOlumlu"])
    axes[0].set_ylim(0, 15500)
    axes[0].set_ylabel("Yorum sayısı")
    axes[0].set_title("IMDB Sınıf ve Bölüm Dağılımı (n = 50.000)")
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 300, f"{v:,}".replace(",", "."), ha="center", fontsize=9)

    q_labels = ["<br /> içeren", "Herhangi HTML\netiketi", "Ham birebir\ntekrar", "Eğitim-test\nçakışması", "Temizlenmiş\ntekrar"]
    q_vals = [
        stats["html_br_review_count"],
        stats["html_any_tag_review_count"],
        stats["exact_duplicates_total"],
        stats["cross_split_exact_overlaps"],
        stats["clean_text_duplicates_total"],
    ]
    q_colors = [AMBER, AMBER, NAVY, CRIMSON, NAVY]
    y_pos = np.arange(len(q_labels))
    hbars = axes[1].barh(y_pos, q_vals, color=q_colors, height=0.58)
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(q_labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Yorum sayısı")
    axes[1].set_title("Ham Veride HTML Kalıntısı ve Tekrar Bulguları")
    axes[1].set_xlim(0, max(q_vals) * 1.24)
    for b, v in zip(hbars, q_vals):
        pct = v / n_total * 100
        axes[1].text(v + 450, b.get_y() + b.get_height() / 2, f"{v:,} (%{pct:.1f})".replace(",", "."), va="center", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage1_imdb_quality.png", bbox_inches="tight")
    plt.close()

    # Figure 2: Token length distribution by sentiment + truncation thresholds
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    clipped_pos = np.clip(pos_lens, 0, 1000)
    clipped_neg = np.clip(neg_lens, 0, 1000)
    bins = np.arange(0, 1025, 25)
    axes[0].hist(clipped_pos, bins=bins, alpha=0.58, color=TEAL, label=f"Olumlu (medyan={stats['clean_pos_median']:.0f})")
    axes[0].hist(clipped_neg, bins=bins, alpha=0.52, color=CRIMSON, label=f"Olumsuz (medyan={stats['clean_neg_median']:.0f})")
    for L in [50, 100, 200, 300, 500]:
        axes[0].axvline(L, color=NAVY, linestyle=":", linewidth=1.0, alpha=0.8)
        axes[0].text(L + 5, axes[0].get_ylim()[1] * 0.92, f"{L}", fontsize=7.5, color=NAVY, rotation=90, va="top")
    axes[0].set_xlabel("Temizlenmiş token sayısı (1000'de kırpıldı)")
    axes[0].set_ylabel("Yorum sayısı")
    axes[0].set_title("Sınıflara Göre Token Uzunluğu Dağılımı")
    axes[0].legend(frameon=False, fontsize=8.5)

    # Truncation ratio curve
    limits = [50, 100, 200, 300, 500]
    rates = [stats["truncation_rate_pct"][str(L)] for L in limits]
    bars2 = axes[1].bar([str(L) for L in limits], rates, color=NAVY, width=0.55)
    axes[1].set_ylim(0, 108)
    axes[1].set_xlabel("Maksimum token sınırı (max_len)")
    axes[1].set_ylabel("Kesilen yorum oranı (%)")
    axes[1].set_title("Seçilen Uzunluk Sınırına Göre Bilgi Kaybı")
    for b, r in zip(bars2, rates):
        axes[1].text(b.get_x() + b.get_width() / 2, r + 2.0, f"%{r:.1f}", ha="center", fontsize=9)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage1_imdb_lengths.png", bbox_inches="tight")
    plt.close()

    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
