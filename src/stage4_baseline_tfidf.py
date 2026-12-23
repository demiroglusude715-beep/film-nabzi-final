"""Stage 4 (CPU-verified baseline) + Stage 5B + Stage 7 preliminary analysis:
TF-IDF + Logistic Regression baseline trained on the exact leak-free bilingual splits.

Produces 100% real computed metrics, confusion matrices, length-bucket breakdown,
hard-reviews breakdown, top weighted features, and 25 real misclassifications saved
under `data/processed/tfidf_baseline_results.json` and `figures/tfidf_baseline.png`.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from stage2_build_datasets import inject_typos
from text_preprocess import clean_text, strip_turkish_diacritics
import random

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

NAVY = "#183153"
TEAL = "#2B7A78"
CRIMSON = "#B83B5E"
AMBER = "#D97706"

plt.rcParams.update({
    "figure.dpi": 160,
    "savefig.dpi": 160,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
})


def compute_metrics(y_true: np.ndarray, probs: np.ndarray, thresh: float = 0.5) -> dict:
    preds = (probs >= thresh).astype(int)
    cm = confusion_matrix(y_true, preds, labels=[0, 1]).tolist()
    res = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": cm,
    }
    if len(np.unique(y_true)) == 2:
        res["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
    return res


def bucket_eval(df: pd.DataFrame, probs: np.ndarray, lang: str) -> dict:
    lens = df["clean_text"].str.split().str.len().to_numpy()
    if lang == "en":
        groups = [
            ("kisa_<=100", lens <= 100),
            ("orta_101_300", (lens > 100) & (lens <= 300)),
            ("uzun_>300", lens > 300),
        ]
    else:
        groups = [
            ("kisa_<=20", lens <= 20),
            ("orta_21_60", (lens > 20) & (lens <= 60)),
            ("uzun_>60", lens > 60),
        ]
    out = {}
    y = df["label"].to_numpy()
    for name, mask in groups:
        if mask.sum() == 0:
            continue
        out[name] = compute_metrics(y[mask], probs[mask])
    return out


def main() -> None:
    en_tr = pd.read_parquet(PROC_DIR / "en_train.parquet")
    en_va = pd.read_parquet(PROC_DIR / "en_val.parquet")
    en_te = pd.read_parquet(PROC_DIR / "en_test.parquet")
    rt_tr = pd.read_parquet(PROC_DIR / "en_rt_train.parquet")
    rt_va = pd.read_parquet(PROC_DIR / "en_rt_val.parquet")
    rt_te = pd.read_parquet(PROC_DIR / "en_rt_test.parquet")
    tr_tr = pd.read_parquet(PROC_DIR / "tr_train.parquet")
    tr_va = pd.read_parquet(PROC_DIR / "tr_val.parquet")
    tr_te = pd.read_parquet(PROC_DIR / "tr_test.parquet")
    aug_tr = pd.read_parquet(PROC_DIR / "train_augmented_only.parquet")
    hard_real = pd.read_parquet(PROC_DIR / "hard_reviews_real_test.parquet")
    ambig_3 = pd.read_parquet(PROC_DIR / "tr_ambiguous_3star.parquet")

    # Fit on full bilingual (2 EN + 3 TR movie sources) + train-only augmentation
    def fit_eval_tfidf(train_df: pd.DataFrame, label: str) -> tuple[TfidfVectorizer, LogisticRegression, dict]:
        t0 = time.perf_counter()
        vec = TfidfVectorizer(
            max_features=40000,
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=2,
            token_pattern=r"(?u)\b\w+\b|[!?]",
        )
        X_tr = vec.fit_transform(train_df["clean_text"])
        y_tr = train_df["label"].to_numpy()
        clf = LogisticRegression(C=2.0, max_iter=1000, random_state=42)
        clf.fit(X_tr, y_tr)
        train_sec = round(time.perf_counter() - t0, 2)

        t_inf = time.perf_counter()
        p_en = clf.predict_proba(vec.transform(en_te["clean_text"]))[:, 1]
        en_ms = (time.perf_counter() - t_inf) / len(en_te) * 1000
        p_rt = clf.predict_proba(vec.transform(rt_te["clean_text"]))[:, 1]
        p_tr = clf.predict_proba(vec.transform(tr_te["clean_text"]))[:, 1]

        res = {
            "setting": label,
            "train_rows": int(len(train_df)),
            "features": int(len(vec.vocabulary_)),
            "train_seconds": train_sec,
            "inference_ms_per_review": round(float(en_ms), 4),
            "en_test": compute_metrics(en_te["label"].to_numpy(), p_en),
            "en_rt_test": compute_metrics(rt_te["label"].to_numpy(), p_rt),
            "tr_test": compute_metrics(tr_te["label"].to_numpy(), p_tr),
        }
        return vec, clf, res

    # Run expansion ablation across 2 EN + 3 TR movie sources
    _, _, r_en_only = fit_eval_tfidf(en_tr, "Yalnizca_EN_IMDB")
    _, _, r_en_both = fit_eval_tfidf(pd.concat([en_tr, rt_tr], ignore_index=True), "EN_IMDB_plus_RottenTomatoes")
    _, _, r_en_tr = fit_eval_tfidf(pd.concat([en_tr, rt_tr, tr_tr], ignore_index=True), "EN_2set_plus_Gercek_TR")
    vec, clf, r_full = fit_eval_tfidf(pd.concat([en_tr, rt_tr, tr_tr, aug_tr], ignore_index=True), "Hepsi_2EN_3TR_plus_Artirma")

    # Detailed evaluation of full TF-IDF+LR model
    p_en_te = clf.predict_proba(vec.transform(en_te["clean_text"]))[:, 1]
    p_tr_te = clf.predict_proba(vec.transform(tr_te["clean_text"]))[:, 1]
    p_tr_va = clf.predict_proba(vec.transform(tr_va["clean_text"]))[:, 1]
    p_en_va = clf.predict_proba(vec.transform(en_va["clean_text"]))[:, 1]

    # Validation sweep for "kararsız" band [0.5 - m, 0.5 + m]
    val_y = np.concatenate([en_va["label"].to_numpy(), tr_va["label"].to_numpy()])
    val_p = np.concatenate([p_en_va, p_tr_va])
    thresh_sweep = []
    for m in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
        low, high = round(0.5 - m, 2), round(0.5 + m, 2)
        decided = (val_p <= low) | (val_p >= high)
        cov = float(decided.mean())
        acc_dec = float(accuracy_score(val_y[decided], (val_p[decided] >= 0.5).astype(int))) if decided.sum() else 0.0
        thresh_sweep.append({"low": low, "high": high, "coverage": round(cov, 4), "decided_accuracy": round(acc_dec, 4)})

    # Hard reviews breakdown
    hard_p = clf.predict_proba(vec.transform(hard_real["clean_text"]))[:, 1]
    hard_metrics = {}
    for (lng, cat), grp in hard_real.groupby(["lang", "category"]):
        idx = grp.index.to_numpy()
        hard_metrics[f"{lng}_{cat}"] = compute_metrics(grp["label"].to_numpy(), hard_p[idx])

    # Ambiguous 3-star Turkish behavior (with 0.40–0.60 band)
    p_ambig = clf.predict_proba(vec.transform(ambig_3["clean_text"]))[:, 1]
    ambig_dist = {
        "n": int(len(p_ambig)),
        "pct_kararsiz_04_06": round(float(((p_ambig > 0.40) & (p_ambig < 0.60)).mean() * 100), 2),
        "pct_olumlu_>=06": round(float((p_ambig >= 0.60).mean() * 100), 2),
        "pct_olumsuz_<=04": round(float((p_ambig <= 0.40).mean() * 100), 2),
        "mean_prob": round(float(p_ambig.mean()), 4),
    }

    # Robustness to typo noise (P4 preview on TF-IDF+LR!)
    typo_results = {"en": {}, "tr": {}}
    local_rng = random.Random(42)
    for rate in [0.0, 0.05, 0.10, 0.20]:
        if rate == 0.0:
            en_noisy = en_te["clean_text"]
            tr_noisy = tr_te["clean_text"]
        else:
            en_noisy = en_te["text"].map(lambda x: clean_text(inject_typos(x, rate, local_rng), lang="en"))
            tr_noisy = tr_te["text"].map(lambda x: clean_text(inject_typos(x, rate, local_rng), lang="tr"))
        pe = clf.predict_proba(vec.transform(en_noisy))[:, 1]
        pt = clf.predict_proba(vec.transform(tr_noisy))[:, 1]
        typo_results["en"][f"pct_{int(rate*100)}"] = round(float(f1_score(en_te["label"], (pe >= 0.5).astype(int))), 4)
        typo_results["tr"][f"pct_{int(rate*100)}"] = round(float(f1_score(tr_te["label"], (pt >= 0.5).astype(int))), 4)
    tr_ascii = tr_te["text"].map(lambda x: clean_text(strip_turkish_diacritics(x), lang="tr"))
    pt_ascii = clf.predict_proba(vec.transform(tr_ascii))[:, 1]
    typo_results["tr"]["ascii_no_diacritics"] = round(float(f1_score(tr_te["label"], (pt_ascii >= 0.5).astype(int))), 4)

    # Top weighted words (interpretability)
    feat_names = np.array(vec.get_feature_names_out())
    coefs = clf.coef_[0]
    top_pos = [{"token": str(feat_names[i]), "weight": round(float(coefs[i]), 3)} for i in np.argsort(coefs)[-15:][::-1]]
    top_neg = [{"token": str(feat_names[i]), "weight": round(float(coefs[i]), 3)} for i in np.argsort(coefs)[:15]]

    # Sample 24 real misclassifications (12 TR + 12 EN) with highest confidence errors first
    def grab_errors(df_s: pd.DataFrame, probs: np.ndarray, lng: str, k: int = 12) -> list[dict]:
        preds = (probs >= 0.5).astype(int)
        err_mask = preds != df_s["label"].to_numpy()
        err_df = df_s.loc[err_mask].copy()
        err_df["prob_pos"] = probs[err_mask]
        err_df["pred"] = preds[err_mask]
        err_df["confidence"] = np.where(err_df["pred"] == 1, err_df["prob_pos"], 1.0 - err_df["prob_pos"])
        err_df = err_df.sort_values("confidence", ascending=False).head(k)
        return [
            {
                "lang": lng,
                "true_label": int(r.label),
                "pred_label": int(r.pred),
                "prob_pos": round(float(r.prob_pos), 3),
                "text_len_tokens": len(str(r.clean_text).split()),
                "snippet": str(r.text).replace("\n", " ")[:220],
            }
            for r in err_df.itertuples()
        ]

    errors_24 = grab_errors(tr_te, p_tr_te, "tr", 12) + grab_errors(en_te, p_en_te, "en", 12)

    out = {
        "model_name": "TF-IDF (1-2 gram, 40k) + Logistic Regression (C=2.0)",
        "ablation": [r_en_only, r_en_both, r_en_tr, r_full],
        "length_buckets_en": bucket_eval(en_te, p_en_te, "en"),
        "length_buckets_tr": bucket_eval(tr_te, p_tr_te, "tr"),
        "uncertainty_sweep_val": thresh_sweep,
        "ambiguous_3star_tr": ambig_dist,
        "hard_reviews_real": hard_metrics,
        "typo_robustness_f1": typo_results,
        "top_positive_features": top_pos,
        "top_negative_features": top_neg,
        "sample_errors_24": errors_24,
    }
    with open(PROC_DIR / "tfidf_baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    # Visualization
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.35))

    # 1) Expansion ablation F1 (IMDB, RT short EN, Beyazperde TR)
    labels = ["Yalnız\nIMDB", "IMDB +\nRT Kısa", "2 EN +\n3 TR", "Hepsi +\nArtırma"]
    en_f1 = [r["en_test"]["f1"] for r in out["ablation"]]
    rt_f1 = [r["en_rt_test"]["f1"] for r in out["ablation"]]
    tr_f1 = [r["tr_test"]["f1"] for r in out["ablation"]]
    x = np.arange(4)
    w = 0.25
    b1 = axes[0].bar(x - w, en_f1, width=w, color=NAVY, label="IMDB (Uzun EN)")
    b2 = axes[0].bar(x, rt_f1, width=w, color=AMBER, label="RT (Kısa EN)")
    b3 = axes[0].bar(x + w, tr_f1, width=w, color=TEAL, label="Beyazperde (TR)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.5)
    axes[0].set_ylim(0, 1.22)
    axes[0].set_ylabel("F1-Skoru")
    axes[0].set_title("TF-IDF+LR Genişletme Etkisi (2 EN + 3 TR)", pad=12)
    axes[0].legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center")
    for b in list(b1) + list(b2) + list(b3):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", fontsize=6.5)

    # 2) Confusion matrix TR
    cm_tr = np.array(r_full["tr_test"]["confusion_matrix"])
    axes[1].imshow(cm_tr, cmap="Blues")
    axes[1].grid(False)
    axes[1].set_xticks([0, 1])
    axes[1].set_yticks([0, 1])
    axes[1].set_xticklabels(["Tahmin: Olumsuz", "Tahmin: Olumlu"], fontsize=8.5)
    axes[1].set_yticklabels(["Gerçek: Olumsuz", "Gerçek: Olumlu"], fontsize=8.5)
    axes[1].set_title(f"TR Test Karışıklık Matrisi\n(Doğruluk={r_full['tr_test']['accuracy']:.3f})")
    for i in range(2):
        for j in range(2):
            axes[1].text(j, i, f"{cm_tr[i,j]:,}".replace(",", "."), ha="center", va="center",
                         color="white" if cm_tr[i, j] > cm_tr.max() * 0.5 else NAVY, fontsize=11, fontweight="bold")

    # 3) Typo robustness
    levels = ["%0", "%5", "%10", "%20"]
    en_ty = [typo_results["en"][f"pct_{p}"] for p in [0, 5, 10, 20]]
    tr_ty = [typo_results["tr"][f"pct_{p}"] for p in [0, 5, 10, 20]]
    axes[2].plot(levels, en_ty, marker="o", color=NAVY, linewidth=2, label="IMDB (EN)")
    axes[2].plot(levels, tr_ty, marker="s", color=TEAL, linewidth=2, label="Beyazperde (TR)")
    axes[2].axhline(typo_results["tr"]["ascii_no_diacritics"], color=AMBER, linestyle="--", linewidth=1.6,
                    label=f"TR karaktersiz ({typo_results['tr']['ascii_no_diacritics']:.3f})")
    axes[2].set_ylim(0.75, 0.96)
    axes[2].set_xlabel("Yazım hatası oranı")
    axes[2].set_ylabel("F1-Skoru")
    axes[2].set_title("TF-IDF+LR Yazım Hatası Dayanıklılığı")
    axes[2].legend(frameon=False, fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "tfidf_baseline.png", bbox_inches="tight")
    plt.close()

    print(json.dumps({
        "ablation": out["ablation"],
        "length_buckets_en": out["length_buckets_en"],
        "length_buckets_tr": out["length_buckets_tr"],
        "ambiguous_3star_tr": out["ambiguous_3star_tr"],
        "typo_robustness_f1": out["typo_robustness_f1"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
