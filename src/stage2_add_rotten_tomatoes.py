"""Integrate Pang & Lee (2005) Rotten Tomatoes short English movie reviews (2nd EN movie dataset).

Keeps the original IMDB `en_test.parquet` untouched for exact benchmark comparability,
saves `en_rt_{train,val,test}.parquet` separately, checks duplicates against IMDB and
within Rotten Tomatoes, updates `dataset_summary.json`, and redraws `figures/stage2_datasets.png`.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from text_preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"

NAVY = "#183153"
TEAL = "#2B7A78"
CRIMSON = "#B83B5E"
AMBER = "#D97706"
SLATE = "#475569"


def norm_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(text).lower())


def main() -> None:
    en_tr = pd.read_parquet(PROC_DIR / "en_train.parquet")
    en_va = pd.read_parquet(PROC_DIR / "en_val.parquet")
    en_te = pd.read_parquet(PROC_DIR / "en_test.parquet")
    tr_tr = pd.read_parquet(PROC_DIR / "tr_train.parquet")
    tr_va = pd.read_parquet(PROC_DIR / "tr_val.parquet")
    tr_te = pd.read_parquet(PROC_DIR / "tr_test.parquet")
    aug_df = pd.read_parquet(PROC_DIR / "train_augmented_only.parquet")

    imdb_keys = set(pd.concat([en_tr["text"], en_va["text"], en_te["text"]]).map(norm_key))

    rt_tr = pd.read_parquet(RAW_DIR / "rt_train.parquet")
    rt_va = pd.read_parquet(RAW_DIR / "rt_val.parquet")
    rt_te = pd.read_parquet(RAW_DIR / "rt_test.parquet")

    raw_total = len(rt_tr) + len(rt_va) + len(rt_te)

    # Deduplicate: prioritize locking test first, then val, then train; exclude any IMDB overlap
    def prep(df: pd.DataFrame, split_name: str, blocked: set[str]) -> tuple[pd.DataFrame, set[str]]:
        df = df.copy()
        df["nk"] = df["text"].map(norm_key)
        df = df[(df["nk"].str.len() >= 3) & (~df["nk"].isin(blocked))].drop_duplicates(subset=["nk"]).copy()
        df["clean_text"] = df["text"].map(lambda x: clean_text(x, lang="en", preserve_emoji=True))
        df = df[df["clean_text"].str.len() > 0].copy()
        out = pd.DataFrame({
            "pair_id": [f"rt_{hashlib.md5(k.encode('utf-8')).hexdigest()[:12]}" for k in df["nk"]],
            "text": df["text"].astype(str).values,
            "clean_text": df["clean_text"].values,
            "label": df["label"].astype(int).values,
            "lang": "en",
            "source": "rotten_tomatoes",
            "method": "original",
            "split": split_name,
        })
        return out, set(df["nk"])

    out_te, k_te = prep(rt_te, "test", imdb_keys)
    out_va, k_va = prep(rt_va, "val", imdb_keys | k_te)
    out_tr, k_tr = prep(rt_tr, "train", imdb_keys | k_te | k_va)

    out_tr.to_parquet(PROC_DIR / "en_rt_train.parquet", index=False)
    out_va.to_parquet(PROC_DIR / "en_rt_val.parquet", index=False)
    out_te.to_parquet(PROC_DIR / "en_rt_test.parquet", index=False)

    # Update dataset_summary.json
    sum_p = PROC_DIR / "dataset_summary.json"
    summary = json.loads(sum_p.read_text(encoding="utf-8"))
    rt_lens_te = out_te["clean_text"].str.split().str.len()
    summary["rotten_tomatoes"] = {
        "source": "cornell-movie-review-data/rotten_tomatoes (Pang & Lee, ACL 2005)",
        "license_note": "HF kartında unknown; Cornell CS akademik araştırma veri seti",
        "raw_total": int(raw_total),
        "train_clean": int(len(out_tr)),
        "val_clean": int(len(out_va)),
        "test_clean": int(len(out_te)),
        "test_neg": int((out_te["label"] == 0).sum()),
        "test_pos": int((out_te["label"] == 1).sum()),
        "mean_tokens_test": round(float(rt_lens_te.mean()), 1),
        "median_tokens_test": float(rt_lens_te.median()),
        "overlap_with_imdb": int(len((k_tr | k_va | k_te) & imdb_keys)),
        "overlap_train_test_rt": int(len(k_tr & k_te)),
    }
    summary["leakage_checks"]["rt_imdb_overlap"] = summary["rotten_tomatoes"]["overlap_with_imdb"]
    summary["leakage_checks"]["rt_train_test_overlap"] = summary["rotten_tomatoes"]["overlap_train_test_rt"]
    sum_p.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # Redraw stage2_datasets.png with BOTH EN movie sources (IMDB + Rotten Tomatoes) and 3 TR sources
    trc = json.loads((PROC_DIR / "tr_dataset_comparison.json").read_text(encoding="utf-8"))
    plt.rcParams.update({
        "figure.dpi": 160, "savefig.dpi": 160, "font.size": 10,
        "axes.titlesize": 11.2, "axes.titleweight": "bold",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "grid.linestyle": "--",
    })
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.4))

    cands = trc["candidates"]
    names = ["TFLai\n(TR)", "BP300\n(TR)", "HUMIR\n(TR Film)", "Rotten T.\n(Kısa EN)"]
    neg_vals = [c["neg_rows"] for c in cands] + [int((out_tr["label"] == 0).sum() + (out_va["label"] == 0).sum() + (out_te["label"] == 0).sum())]
    pos_vals = [c["pos_rows"] for c in cands] + [int((out_tr["label"] == 1).sum() + (out_va["label"] == 1).sum() + (out_te["label"] == 1).sum())]
    x = np.arange(len(names)); w = 0.35
    b1 = axes[0].bar(x - w / 2, neg_vals, width=w, color=CRIMSON, label="Olumsuz")
    b2 = axes[0].bar(x + w / 2, pos_vals, width=w, color=TEAL, label="Olumlu")
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8.8)
    axes[0].set_ylabel("Temiz ikili yorum sayısı")
    axes[0].set_title("Eklenen TR ve 2. EN Film Yorum Veri Setleri")
    axes[0].legend(frameon=False)
    axes[0].set_ylim(0, max(pos_vals) * 1.15)
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 500, f"{h:,}".replace(",", "."), ha="center", fontsize=6.9)

    cats = ["IMDB\nEğitim", "IMDB\nTest", "RT Kısa\nEğitim", "RT Kısa\nTest", "TR\nEğitim", "TR\nTest", "Yalnız Eğitim\nArtırma"]
    cnts = [len(en_tr), len(en_te), len(out_tr), len(out_te), len(tr_tr), len(tr_te), len(aug_df)]
    cols = [NAVY, NAVY, SLATE, SLATE, TEAL, TEAL, AMBER]
    bars = axes[1].bar(range(len(cats)), cnts, color=cols, width=0.62)
    axes[1].set_xticks(range(len(cats))); axes[1].set_xticklabels(cats, fontsize=8.1)
    axes[1].set_ylabel("Örnek sayısı")
    axes[1].set_title("Sızıntısız İki Dilli Bölümler (2 EN + 3 TR Film Seti)")
    axes[1].set_ylim(0, max(cnts) * 1.18)
    for b, c in zip(bars, cnts):
        axes[1].text(b.get_x() + b.get_width() / 2, c + 650, f"{c:,}".replace(",", "."), ha="center", fontsize=7.4)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "stage2_datasets.png", bbox_inches="tight")
    plt.close()

    print(json.dumps(summary["rotten_tomatoes"], ensure_ascii=False, indent=2))
    print("Leakage checks:", summary["leakage_checks"])


if __name__ == "__main__":
    main()
