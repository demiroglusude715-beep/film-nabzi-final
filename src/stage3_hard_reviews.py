"""Stage 3: Build a 100% REAL hard-reviews evaluation suite (never fake manual labels!).

Extracts challenging subsets directly from the locked REAL `en_test` and `tr_test`
reviews using transparent linguistic pattern rules, AND packages real human-annotated
irony benchmarks (`IronyTR` 600 TR sentences + `TweetEval/SemEval-2018` 784 EN tweets)
for cross-domain irony testing. Also mines an ambiguous-rating Turkish set
(`2.5–3.5` stars from Beyazperde) to study "kararsız" (uncertain) behavior honestly!

Synthetic adversarial examples are explicitly tagged `method="synthetic_diagnostic"`
and stored in a separate file (`hard_synthetic_diagnostic.csv`) so they are NEVER
mixed into real test metrics.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd

from text_preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
PROC_DIR.mkdir(parents=True, exist_ok=True)

# Transparent regex rules strictly for categorizing REAL held-out test reviews
RULES_TR: Dict[str, re.Pattern[str]] = {
    "olumsuzluk": re.compile(r"\b(hiç fena değil|fena değil|kötü değil|hiç kötü değil|beğenmedim değil|sıkıcı değil|pişman olmazsınız|değil ama|olmamış değil)\b", re.IGNORECASE),
    "karisik_duygu": re.compile(r"\b(güzel ama|harika ama|iyi ama|beğendim ama|kötü ama|sıkıcı ama|fakat|ancak|bir yandan|eksik yanları|artıları)\b", re.IGNORECASE),
    "argo": re.compile(r"\b(çöp|cop|rezalet|saçma|sacma|boktan|berbat|efsane|müq|muq|sardı|sardi|bomboş|bombos|kafayı|aşırı iyi|kıyak|tırışka)\b", re.IGNORECASE),
    "emoji_ve_ifade": re.compile(r"[:;=][-']?[)D(/]|<3|[\U0001F300-\U0001FAFF\u2600-\u27BF]", re.UNICODE),
    "dolayli_anlatim": re.compile(r"\b(vakit ayırmaya|zamanınıza yazık|daha iyisi olabilirdi|beklentimin altında|tadı damağımda|uyku ilacı|koltuğa yapıştırdı|şans verilebilir|bir kere izlenir)\b", re.IGNORECASE),
    "kod_karistirma": re.compile(r"\b(overrated|underrated|plot twist|soundtrack|cringe|acting|spoiler|cast|pacing|ending|masterpiece|cgi)\b", re.IGNORECASE),
}

RULES_EN: Dict[str, re.Pattern[str]] = {
    "olumsuzluk": re.compile(r"\b(not bad|not terrible|not awful|hardly bad|can't complain|cannot complain|not as bad|not good|never boring|don't miss)\b", re.IGNORECASE),
    "karisik_duygu": re.compile(r"\b(however|although|on the other hand|good but|great but|bad but|mixed feelings|flawed but|unfortunately)\b", re.IGNORECASE),
    "argo": re.compile(r"\b(trash|crap|sucks|awesome|epic|cringe|cheesy|lame|kickass|meh|overrated|underrated|rip-?off)\b", re.IGNORECASE),
    "emoji_ve_ifade": re.compile(r"[:;=][-']?[)D(/]|<3|[\U0001F300-\U0001FAFF\u2600-\u27BF]", re.UNICODE),
    "dolayli_anlatim": re.compile(r"\b(waste of time|worth watching|left something to be desired|could have been better|had potential|fell flat|kept me on the edge|put me to sleep)\b", re.IGNORECASE),
}

# Real Turkish character omission (yazım hatası/karaktersiz) indicator inside real reviews
TYPO_LIKE_TR_RE = re.compile(r"\b(cok|guzel|kotu|degil|hic|sikici|olmus|gercekten|mukemmel|oyunculugu|senaryosu|begenmedim|izlemeyin)\b", re.IGNORECASE)


def mine_subset(df: pd.DataFrame, rules: Dict[str, re.Pattern[str]], lang: str, max_per_cat: int = 120) -> List[dict]:
    rows: List[dict] = []
    for cat, pat in rules.items():
        matched = df[df["text"].str.contains(pat, regex=True)]
        if len(matched) == 0:
            continue
        # Stratified-like cap preserving pos/neg when available
        pos = matched[matched["label"] == 1].head(max_per_cat // 2)
        neg = matched[matched["label"] == 0].head(max_per_cat // 2)
        sub = pd.concat([pos, neg], ignore_index=True)
        for r in sub.itertuples():
            rows.append({
                "pair_id": r.pair_id,
                "category": cat,
                "lang": lang,
                "text": r.text,
                "clean_text": r.clean_text,
                "label": int(r.label),
                "source": r.source,
                "method": "real_heldout_rule_tagged",
            })
    if lang == "tr":
        typo_m = df[df["text"].str.contains(TYPO_LIKE_TR_RE, regex=True)]
        sub = pd.concat([typo_m[typo_m["label"] == 1].head(max_per_cat // 2), typo_m[typo_m["label"] == 0].head(max_per_cat // 2)])
        for r in sub.itertuples():
            rows.append({
                "pair_id": r.pair_id,
                "category": "yazim_karaktersiz",
                "lang": "tr",
                "text": r.text,
                "clean_text": r.clean_text,
                "label": int(r.label),
                "source": r.source,
                "method": "real_heldout_rule_tagged",
            })
    return rows


def main() -> None:
    tr_test = pd.read_parquet(PROC_DIR / "tr_test.parquet")
    en_test = pd.read_parquet(PROC_DIR / "en_test.parquet")

    rows = []
    rows.extend(mine_subset(tr_test, RULES_TR, "tr", max_per_cat=120))
    rows.extend(mine_subset(en_test, RULES_EN, "en", max_per_cat=120))
    hard_real = pd.DataFrame(rows)
    hard_real.to_parquet(PROC_DIR / "hard_reviews_real_test.parquet", index=False)

    # Real cross-domain irony benchmarks (for auxiliary irony head / warning analysis)
    irony_tr = pd.read_csv(RAW_DIR / "ironytr_val.csv")
    irony_tr["lang"] = "tr"
    irony_tr["source"] = "IronyTR (Ozturk et al., 2021)"
    irony_tr["clean_text"] = irony_tr["text"].map(lambda x: clean_text(x, lang="tr", preserve_emoji=True))
    irony_tr.to_parquet(PROC_DIR / "irony_tr_real.parquet", index=False)

    ir_en_tr = pd.read_parquet(RAW_DIR / "tweeteval_irony_train.parquet")
    ir_en_te = pd.read_parquet(RAW_DIR / "tweeteval_irony_test.parquet")
    ir_en_tr["split"] = "train"
    ir_en_te["split"] = "test"
    irony_en = pd.concat([ir_en_tr, ir_en_te], ignore_index=True)
    irony_en["lang"] = "en"
    irony_en["source"] = "SemEval-2018 Task 3 (tweet_eval)"
    irony_en["clean_text"] = irony_en["text"].map(lambda x: clean_text(x, lang="en", preserve_emoji=True))
    irony_en.to_parquet(PROC_DIR / "irony_en_real.parquet", index=False)

    # Ambiguous real Turkish movie reviews (star 3.0) for "kararsız" threshold evaluation
    tflai = pd.read_csv(RAW_DIR / "tflai_tr_movies.csv")
    tflai["star"] = tflai["point"].map(lambda v: float(str(v).strip().replace(",", ".")))
    ambig = tflai[tflai["star"] == 3.0].sample(n=min(600, (tflai["star"] == 3.0).sum()), random_state=42).copy()
    ambig_out = pd.DataFrame({
        "text": ambig["comment"].astype(str).str.strip(),
        "clean_text": ambig["comment"].astype(str).map(lambda x: clean_text(x, lang="tr", preserve_emoji=True)),
        "star": ambig["star"].values,
        "lang": "tr",
        "source": "tflai_beyazperde_3star",
        "category": "belirsiz_3yildiz",
    })
    ambig_out.to_parquet(PROC_DIR / "tr_ambiguous_3star.parquet", index=False)

    # Separate diagnostic synthetic set (NOT used in real test metrics!)
    synth_diag = pd.DataFrame([
        {"category": "ironi", "lang": "tr", "text": "Harika film, özellikle 2 saat boyunca uyumak isteyenlere birebir.", "expected": 0, "note": "ironi"},
        {"category": "ironi", "lang": "tr", "text": "Oscar ödüllerini boşuna dağıtıyorlar, bu başyapıt varken!", "expected": 0, "note": "ironi"},
        {"category": "olumsuzluk", "lang": "tr", "text": "Hiç fena değil, hatta beklediğimden çok iyiydi.", "expected": 1, "note": "cift_olumsuzluk"},
        {"category": "olumsuzluk", "lang": "tr", "text": "İyi değil, güzel değil, kesinlikle izlemeyin.", "expected": 0, "note": "olumsuzluk"},
        {"category": "emoji_ters", "lang": "tr", "text": "Harika film 🤮", "expected": 0, "note": "emoji_tersine_cevirir"},
        {"category": "emoji_ters", "lang": "tr", "text": "İlk başta sıkıcı sandım ama sonu efsaneydi 🔥👏", "expected": 1, "note": "karisik_sonu_iyi"},
        {"category": "kod_karistirma", "lang": "mixed", "text": "Oyunculuk next level ama ending aşırı weak kalmış.", "expected": -1, "note": "karisik"},
        {"category": "notr", "lang": "tr", "text": "Film 124 dakika sürüyor ve cuma günü vizyona girdi.", "expected": -1, "note": "duygu_icermeyen"},
        {"category": "ironi", "lang": "en", "text": "Oh brilliant, another two hours of my life I will never get back.", "expected": 0, "note": "irony"},
        {"category": "olumsuzluk", "lang": "en", "text": "Not bad at all, actually really enjoyed the second half.", "expected": 1, "note": "negation"},
        {"category": "emoji_ters", "lang": "en", "text": "Amazing masterpiece 😴🤮", "expected": 0, "note": "emoji_flip"},
        {"category": "notr", "lang": "en", "text": "The movie was directed in 2019 and runs for 112 minutes.", "expected": -1, "note": "no_sentiment"},
    ])
    synth_diag.to_csv(PROC_DIR / "hard_synthetic_diagnostic.csv", index=False)

    summary = {
        "hard_real_total": int(len(hard_real)),
        "hard_real_by_lang_category": {
            f"{k[0]}_{k[1]}": int(v)
            for k, v in hard_real.groupby(["lang", "category"]).size().items()
        },
        "irony_tr_rows": int(len(irony_tr)),
        "irony_tr_labels": {str(k): int(v) for k, v in irony_tr["label"].value_counts().items()},
        "irony_en_train_rows": int(len(ir_en_tr)),
        "irony_en_test_rows": int(len(ir_en_te)),
        "tr_ambiguous_3star_rows": int(len(ambig_out)),
        "synthetic_diagnostic_rows": int(len(synth_diag)),
    }
    with open(PROC_DIR / "stage3_hard_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
