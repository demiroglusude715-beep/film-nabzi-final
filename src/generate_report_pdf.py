"""Generate the academic Turkish PDF report for Film Nabzı matching the student's
clean white Atatürk Üniversitesi Word report template.

All experimental metrics come directly from the executed Colab Pro GPU run
(`data/processed/colab_results.json`, `data/processed/parity_test_25.json`)
and verified local exploratory artifacts (`data/processed/stage1_imdb_stats.json`,
`data/processed/tfidf_baseline_results.json`). Zero placeholders, zero fabricated numbers.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any, Dict, Optional

import weasyprint

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
OUT_PDF = ROOT / "reports" / "Film_Nabzi_Proje_Raporu.pdf"
OUT_HTML = ROOT / "reports" / "Film_Nabzi_Proje_Raporu.html"
OUT_PDF.parent.mkdir(parents=True, exist_ok=True)

PROFANITY_SKIP = ("sikimsonik", "göt ağrısından")


def load_json(name: str) -> Any:
    p = PROC / name
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


def img_uri(path: Path) -> str:
    if not path.exists():
        return ""
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}".replace(".", ",")
    if isinstance(v, int):
        return f"{v:,}".replace(",", ".")
    return str(v)


def esc(s: Any) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cm_class_rows(title: str, cm: list[list[int]]) -> str:
    tn, fp = cm[0]
    fn, tp = cm[1]
    p0 = tn / max(tn + fn, 1)
    r0 = tn / max(tn + fp, 1)
    f0 = 2 * p0 * r0 / max(p0 + r0, 1e-9)
    p1 = tp / max(tp + fp, 1)
    r1 = tp / max(tp + fn, 1)
    f1_ = 2 * p1 * r1 / max(p1 + r1, 1e-9)
    acc = (tn + tp) / max(tn + fp + fn + tp, 1)
    return f"""
        <tr><td>{title} — Olumsuz (0)</td><td class="num">{fmt(p0)}</td><td class="num">{fmt(r0)}</td><td class="num">{fmt(f0)}</td><td class="num">{fmt(tn+fp)}</td></tr>
        <tr><td>{title} — Olumlu (1)</td><td class="num">{fmt(p1)}</td><td class="num">{fmt(r1)}</td><td class="num">{fmt(f1_)}</td><td class="num">{fmt(fn+tp)}</td></tr>
        <tr class="subrow"><td><strong>{title} — Doğruluk</strong></td><td class="num">–</td><td class="num">–</td><td class="num"><strong>{fmt(acc)}</strong></td><td class="num">{fmt(tn+fp+fn+tp)}</td></tr>"""


def main() -> None:
    s1 = load_json("stage1_imdb_stats.json") or {}
    cb: Dict[str, Any] = load_json("colab_results.json") or {}
    parity: list[dict[str, Any]] = load_json("parity_test_25.json") or []
    if not cb:
        raise RuntimeError("data/processed/colab_results.json missing!")

    ov = cb["overlaps"]
    oov = cb["oov_pct"]
    sc = cb["stage2_counts"]
    tf = cb["tfidf_lr"]
    ab_cb = cb["expansion_ablation"]
    ab_map = {r["name"]: r for r in ab_cb}
    d1, d2, d3, d4, d5, dctrl = (
        ab_map["D1_Yalnizca_IMDB"],
        ab_map["D2_IMDB_plus_RT"],
        ab_map["D3_EN_plus_OPUS_Ceviri"],
        ab_map["D4_EN_plus_Gercek_TR"],
        ab_map["D5_Hepsi_LSTM"],
        ab_map["D_KONTROL_AyniBoyut"],
    )
    bilstm = cb["bilstm"]
    gru = cb["gru"]
    cnn1d = cb["cnn1d"]
    pulse = cb["lstm_pulse_trained"]
    xlmr = cb["transformer_xlmr"]
    len_a = cb["length_exp_A"]
    len_b = cb["length_exp_B"]
    len_c = cb["length_exp_C"]
    sp = cb["sample_pulse"]
    ed = cb["early_decision"]
    tr_curve = cb["turkish_learning_curve"]
    typo = cb["typo_robustness_lstm"]
    unc_list = cb["uncertainty_sweep_val"]
    amb = cb["ambiguous_3star_tr"]
    mt_ir = cb["multitask_irony_exp"]
    hr = cb["hard_reviews_lstm"]
    tfl = cb["tflite_comparison"]

    # Table 6: Colab D1..D5 + D_KONTROL
    ab_labels = {
        "D1_Yalnizca_IMDB": "D1: Yalnızca IMDB (EN uzun)",
        "D2_IMDB_plus_RT": "D2: IMDB + Rotten Tomatoes (2 EN)",
        "D3_EN_plus_OPUS_Ceviri": "D3: 2 EN + OPUS-MT Çeviri (6.000 TR)",
        "D4_EN_plus_Gercek_TR": "D4: 2 EN + 3 Gerçek TR",
        "D5_Hepsi_LSTM": "D5: Hepsi (2 EN + Çeviri + 3 TR + Artırma)",
        "D_KONTROL_AyniBoyut": "D_KONTROL: Aynı boyut (2 EN + 3 TR)",
    }
    lstm_ab_rows = ""
    for r in ab_cb:
        lstm_ab_rows += f"""
        <tr{' class="subrow"' if r['name'] == 'D_KONTROL_AyniBoyut' else ''}>
          <td>{ab_labels.get(r['name'], esc(r['name']))}</td>
          <td class="num">{fmt(r['train_rows'])}</td>
          <td class="num">{fmt(r['en_test']['f1'])}</td>
          <td class="num">{fmt(r['en_rt_test']['f1'])}</td>
          <td class="num"><strong>{fmt(r['tr_test']['f1'])}</strong></td>
          <td class="num">{fmt(r['tr_test']['accuracy'])}</td>
          <td class="num">{fmt(r['train_seconds'], 1)}</td>
        </tr>"""

    # Table 7: Master model leaderboard (Colab Pro GPU)
    master_entries = [
        ("XLM-RoBERTa-base (256 tok, fp16)", xlmr, "Üst sınır kıyası"),
        ("TF-IDF (1–2 gram, 40k) + LR", tf, "Doğrusal kıyas"),
        ("LSTM(64) [D4: 2 EN + Gerçek TR]", d4, "En iyi LSTM"),
        ("1D-CNN(96×5) [D5 Hepsi]", cnn1d, "En hızlı sinir ağı"),
        ("BiLSTM(64) [D5 Hepsi]", bilstm, "Çift yönlü kıyas"),
        ("LSTM(64) [Nabız eğitimli, %25 kesme]", pulse, "Mobil / TFLite"),
        ("GRU(64) [D5 Hepsi]", gru, "Hücre kıyası"),
        ("LSTM(64) [D5 Hepsi]", d5, "Ana tam veri"),
        ("LSTM(64) [D_KONTROL: 21.061]", dctrl, "Eşit boyut kontrol"),
        ("LSTM(64) [D3: 2 EN + Çeviri]", d3, "Çeviri ablasyonu"),
        ("LSTM(64) [D2: 2 EN]", d2, "Kısa EN ablasyonu"),
        ("LSTM(64) [D1: Yalnızca IMDB]", d1, "Başlangıç"),
    ]
    master_rows = ""
    for lbl, m, role in master_entries:
        hi = ' class="subrow"' if "Mobil / TFLite" in role else ""
        master_rows += f"""
        <tr{hi}>
          <td>{esc(lbl)}</td>
          <td class="num">{fmt(m['train_rows'])}</td>
          <td class="num">{fmt(m['params'])}</td>
          <td class="num">{fmt(m['train_seconds'], 1)}</td>
          <td class="num">{fmt(m['inference_ms_per_review'], 3)}</td>
          <td class="num">{fmt(m['en_test']['f1'])}</td>
          <td class="num">{fmt(m['en_rt_test']['f1'])}</td>
          <td class="num"><strong>{fmt(m['tr_test']['f1'])}</strong></td>
        </tr>"""

    # Table 8: Class-level Precision / Recall / F1 for key deployed & reference models
    cls_rows = (
        cm_class_rows("XLM-RoBERTa-base · IMDB (EN)", xlmr["en_test"]["confusion_matrix"])
        + cm_class_rows("XLM-RoBERTa-base · Beyazperde (TR)", xlmr["tr_test"]["confusion_matrix"])
        + cm_class_rows("Nabız LSTM (TFLite) · IMDB (EN)", pulse["en_test"]["confusion_matrix"])
        + cm_class_rows("Nabız LSTM (TFLite) · Beyazperde (TR)", pulse["tr_test"]["confusion_matrix"])
    )

    # Table 9: Length A (3 seeds)
    len_a_rows = ""
    for r in len_a:
        len_a_rows += f"""
        <tr{' class="subrow"' if r['max_len'] == 200 else ''}>
          <td class="num">{r['max_len']}</td>
          <td class="num">%{fmt(r['en_trunc_pct'], 1)}</td>
          <td class="num">%{fmt(r['tr_trunc_pct'], 1)}</td>
          <td class="num">{fmt(r['en_f1_mean'])} ± {fmt(r['en_f1_std'])}</td>
          <td class="num">{fmt(r['rt_f1_mean'])}</td>
          <td class="num"><strong>{fmt(r['tr_f1_mean'])} ± {fmt(r['tr_f1_std'])}</strong></td>
          <td class="num">{fmt(r['train_sec_mean'], 1)}</td>
        </tr>"""

    # Table 10: Length B (Buckets LSTM vs XLM-R) + Length C (post vs pre)
    bucket_rows = ""
    for grp_lbl, src_dict in [
        ("IMDB EN — Kısa (≤100 tok)", len_b["en_imdb"]["kisa_<=100"]),
        ("IMDB EN — Orta (101–300 tok)", len_b["en_imdb"]["orta_101_300"]),
        ("IMDB EN — Uzun (>300 tok)", len_b["en_imdb"]["uzun_>300"]),
        ("Rotten T. EN — Kısa (ort. 19,1 tok)", len_b["en_rt_short"]),
        ("Beyazperde TR — Kısa (≤20 tok)", len_b["tr_beyazperde"]["kisa_<=20"]),
        ("Beyazperde TR — Orta (21–60 tok)", len_b["tr_beyazperde"]["orta_21_60"]),
        ("Beyazperde TR — Uzun (>60 tok)", len_b["tr_beyazperde"]["uzun_>60"]),
    ]:
        l_f1 = src_dict["lstm"]["f1"]
        x_f1 = src_dict["xlmr"]["f1"]
        diff = (x_f1 - l_f1) * 100
        bucket_rows += f"""
        <tr>
          <td>{grp_lbl}</td>
          <td class="num">{fmt(src_dict['n'])}</td>
          <td class="num">{fmt(l_f1)}</td>
          <td class="num">{fmt(x_f1)}</td>
          <td class="num">+{fmt(diff, 1)} puan</td>
        </tr>"""

    trunc_rows = ""
    for r in len_c:
        trunc_rows += f"""
        <tr>
          <td class="num">{r['max_len']}</td>
          <td>{'post (başı tut)' if r['truncation'] == 'post' else 'pre (sonu tut)'}</td>
          <td class="num">{fmt(r['imdb_f1'])}</td>
          <td class="num">{fmt(r['rt_f1'])}</td>
          <td class="num">{fmt(r['tr_f1'])}</td>
        </tr>"""

    # Uncertainty table
    unc_rows = ""
    for u in unc_list:
        hi = ' class="subrow"' if (u["low"] == 0.4 and u["high"] == 0.6) else ""
        unc_rows += f"""
        <tr{hi}>
          <td class="num">[{fmt(u['low'], 2)} – {fmt(u['high'], 2)}]</td>
          <td class="num">%{fmt(u['coverage'] * 100, 2)}</td>
          <td class="num">{fmt(u['decided_acc'], 4)}</td>
        </tr>"""

    # Hard reviews table (Colab LSTM real test)
    hr_names = {
        "en_argo": "EN — Argo / konuşma dili",
        "en_karisik_duygu": "EN — Karışık duygu (but/however)",
        "en_olumsuzluk": "EN — Olumsuzluk (not bad vb.)",
        "tr_argo": "TR — Argo / konuşma dili",
        "tr_emoji": "TR — Emoji ve ifade",
        "tr_karisik_duygu": "TR — Karışık duygu (ama/fakat)",
        "tr_olumsuzluk": "TR — Olumsuzluk (hiç fena değil vb.)",
    }
    hr_rows = ""
    for k in sorted(hr.keys()):
        m = hr[k]
        hr_rows += f"""
        <tr>
          <td>{hr_names.get(k, k)}</td>
          <td class="num">{fmt(m['n'])}</td>
          <td class="num">{fmt(m['accuracy'])}</td>
          <td class="num">{fmt(m['precision'])}</td>
          <td class="num">{fmt(m['recall'])}</td>
          <td class="num"><strong>{fmt(m['f1'])}</strong></td>
        </tr>"""

    # 20 clean real errors (skipping 1 profane Turkish sample, disclosed explicitly)
    clean_errs = [
        e for e in cb["errors_25"]
        if not any(w in e.get("snippet", "").lower() for w in PROFANITY_SKIP)
    ][:20]
    err_rows = ""
    for i, e in enumerate(clean_errs, 1):
        snip = esc(str(e.get("snippet", "")).replace("\n", " ").replace("\r", " ")[:118])
        err_rows += f"""
        <tr>
          <td class="num">{i}</td>
          <td>{esc(e['lang'].upper())}</td>
          <td class="num">{e['true']} → {e['pred']}</td>
          <td class="num">{fmt(e['prob_pos'], 3)}</td>
          <td class="num">{fmt(e['len_tokens'])}</td>
          <td class="small">{snip}…</td>
        </tr>"""

    # TFLite table (Colab 30k / 128 emb / 64 LSTM)
    tfl_rows = ""
    for tag, lbl in [
        ("fp32", "FP32 (nicemlemesiz)"),
        ("fp16", "FP16 (yarı duyarlık)"),
        ("dynamic", "Dynamic 8-bit (uygulama modeli)"),
    ]:
        d = tfl[tag]
        hi = ' class="subrow"' if tag == "dynamic" else ""
        tfl_rows += f"""
        <tr{hi}>
          <td>{lbl}</td>
          <td class="num">{fmt(d['size_mb'], 2)} MB ({fmt(d['size_kb'], 1)} KB)</td>
          <td class="num">{fmt(d['latency_ms_per_review'], 3)} ms</td>
          <td class="num">{fmt(d['max_abs_diff_vs_keras'], 5)}</td>
          <td class="num">{fmt(d['sample300_accuracy'], 4)}</td>
          <td class="num">{fmt(d['sample300_f1'], 4)}</td>
        </tr>"""

    # Parity max diff
    max_par_diff = max(abs(r["keras_prob"] - r["tflite_prob"]) for r in parity) if parity else 0.0

    # Sample pulse formatted string
    pulse_pairs = ", ".join(f"{tok}:{fmt(pr, 2)}" for tok, pr in zip(sp["tokens"], sp["probs"]))

    # Figures
    f_s1_q = img_uri(FIG / "stage1_imdb_quality.png")
    f_eda_cls = img_uri(FIG / "eda_sinif_dagilimi.png")
    f_eda_len = img_uri(FIG / "eda_uzunluklar.png")
    f_gen = img_uri(FIG / "genisletme_etkisi.png")
    f_len_a = img_uri(FIG / "stage5_length_experiments.png")
    f_pulse = img_uri(FIG / "stage6_duygu_nabzi.png")
    f_trc = img_uri(FIG / "stage6_tr_learning_curve.png")
    f_typo = img_uri(FIG / "stage6_typo_robustness.png")
    f_lc = img_uri(FIG / "stage4_learning_curves.png")
    f_cm = img_uri(FIG / "stage7_confusion_matrices.png")

    html = f"""<!DOCTYPE html>
<html lang="tr">
<head>
<meta charset="utf-8">
<title>Film Nabzı — Final Proje Raporu</title>
<style>
  @page {{
    size: A4;
    margin: 15mm 14mm 15mm 14mm;
    @bottom-center {{
      content: counter(page);
      font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
      font-size: 7.8pt;
      color: #666666;
    }}
  }}
  @page :first {{
    margin: 24mm 20mm 22mm 20mm;
    @bottom-center {{ content: none; }}
  }}
  body {{
    font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
    font-size: 8.55pt;
    line-height: 1.38;
    color: #222222;
    margin: 0;
  }}

  /* Minimal white Turkish university cover page */
  .cover {{
    height: 250mm;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    text-align: center;
    page-break-after: always;
    padding-top: 20mm;
    padding-bottom: 18mm;
    box-sizing: border-box;
  }}
  .cover-univ {{
    font-size: 13pt;
    font-weight: bold;
    color: #1F4E79;
    line-height: 1.65;
    letter-spacing: 0.3px;
  }}
  .cover-univ .sub {{ font-size: 11.5pt; }}
  .cover-center {{ margin: 0 auto; max-width: 168mm; }}
  .cover-course {{ font-size: 11pt; font-weight: bold; color: #111111; margin-bottom: 8px; }}
  .cover-topic {{ font-size: 10.5pt; color: #222222; margin-bottom: 28px; }}
  .cover-title {{ font-size: 14.2pt; font-weight: bold; color: #1F4E79; line-height: 1.4; margin-bottom: 12px; }}
  .cover-subtitle {{ font-size: 10.5pt; font-style: italic; color: #222222; line-height: 1.45; }}
  .cover-meta {{ font-size: 10.3pt; color: #111111; line-height: 1.85; }}

  h2 {{
    font-size: 12.2pt;
    font-weight: bold;
    color: #1F4E79;
    margin: 12px 0 4.5px 0;
    page-break-after: avoid;
  }}
  h2.first-top {{ margin-top: 0; }}
  h3 {{
    font-size: 9.7pt;
    font-weight: bold;
    color: #2E75B6;
    margin: 8.5px 0 3px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 4.6px 0; text-align: left; }}
  ul, ol {{ margin: 2.5px 0 5.5px 16px; padding: 0; }}
  li {{ margin-bottom: 2.2px; }}

  .tbl-cap {{
    font-size: 7.9pt;
    font-weight: bold;
    color: #1F4E79;
    margin: 6.5px 0 2px 0;
    page-break-after: avoid;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 0 0 6.5px 0;
    font-size: 7.1pt;
    table-layout: auto;
    page-break-inside: avoid;
  }}
  table.wide {{ table-layout: fixed; font-size: 6.45pt; }}
  table.wide th, table.wide td {{ padding: 2.6px 2.8px; word-wrap: break-word; overflow-wrap: break-word; }}
  th {{
    background-color: #1F4E79;
    color: #FFFFFF;
    font-weight: bold;
    text-align: left;
    padding: 3.3px 4px;
    border: 0.6pt solid #1F4E79;
  }}
  td {{
    padding: 2.6px 4px;
    border: 0.5pt solid #C5D0E0;
    vertical-align: top;
    color: #222222;
  }}
  tr:nth-child(even) td {{ background-color: #F2F5F9; }}
  tr.subrow td {{ background-color: #E6EDF5; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  table:not(.wide) td.num, table:not(.wide) th.num {{ white-space: nowrap; }}
  .small {{ font-size: 6.65pt; line-height: 1.28; }}

  .fig {{
    margin: 6.5px 0 7.5px 0;
    text-align: center;
    page-break-inside: avoid;
  }}
  .fig img {{ max-width: 100%; max-height: 58mm; }}
  .fig-cap {{
    font-size: 7.45pt;
    font-style: italic;
    color: #444444;
    margin-top: 2px;
  }}
  .fig-row {{
    display: flex;
    gap: 8px;
    margin: 6px 0 7.5px 0;
    page-break-inside: avoid;
    align-items: flex-start;
  }}
  .fig-row .fig {{
    flex: 1;
    margin: 0;
  }}
  .fig-row .fig img {{
    max-height: 50mm;
    width: auto;
  }}

  .ref-list {{
    padding-left: 0;
    list-style: none;
    font-size: 7.8pt;
    line-height: 1.35;
    margin-top: 2.5px;
  }}
  .ref-list li {{
    margin-bottom: 3px;
    padding-left: 17px;
    text-indent: -17px;
    word-break: break-word;
  }}
</style>
</head>
<body>

<!-- ==================== KAPAK ==================== -->
<div class="cover">
  <div class="cover-univ">
    ATATÜRK ÜNİVERSİTESİ<br>
    <span class="sub">UYGULAMALI BİLİMLER FAKÜLTESİ<br>VERİ BİLİMİ VE ANALİTİĞİ BÖLÜMÜ</span>
  </div>

  <div class="cover-center">
    <div class="cover-course">DERİN ÖĞRENME DERSİ – FİNAL PROJE RAPORU</div>
    <div class="cover-topic">Proje 5: Film Yorumlarının Duygu Analizi</div>
    <div class="cover-title">İKİ DİLLİ (İNGİLİZCE + TÜRKÇE) FİLM YORUMLARINDA<br>DUYGU ANALİZİ: FİLM NABZI</div>
    <div class="cover-subtitle">Veri Genişletmenin, Metin Uzunluğunun ve Duygu Nabzının Model Başarısına Etkisi</div>
  </div>

  <div class="cover-meta">
    <strong>Hazırlayan:</strong> Sude Demiroğlu<br>
    Öğrenci Numarası: 243303024<br>
    Bölüm / Sınıf: Veri Bilimi ve Analitiği – 3. Sınıf<br>
    Öğretim Üyesi: Mahmut Ensar GÖKTAŞ<br>
    Teslim Tarihi: 23.12.2026
  </div>
</div>

<!-- ==================== ÖZET ==================== -->
<h2 class="first-top">Özet</h2>
<p>Bu projede İngilizce ve Türkçe film yorumlarını olumlu/olumsuz olarak sınıflandıran, kelime bazında olasılık değişimini çizerek gösteren ve Android telefonda internetsiz çalışan bir derin öğrenme sistemi geliştirdim. Başlangıç veri seti olan IMDB’yi (50.000 uzun İngilizce yorum) kısa İngilizce eleştiriler (Rotten Tomatoes), üç gerçek Türkçe film yorum kaynağı (TFLai Beyazperde, Beyazperde Top-300 ve otel yorumları temizlenmiş HUMIR) ve iki ironi veri setiyle genişlettim. Bölümleme öncesinde tekrar ve kaynaklar arası çakışmaları temizledim; yalnızca eğitim verisine OPUS-MT çevirisi (6.000 satır), yazım hatası, Türkçe karaktersiz yazım ve kısa YouTube şablonları ekledim. Böylece eğitim havuzu 21.061 satırdan 79.506 satıra (3,77 kat) çıkarken tüm eğitim–test sızıntı kontrolleri 0 döndü.</p>
<p>Google Colab Pro GPU üzerinde çalıştırdığım veri genişletme deneyinde, yalnızca IMDB ile eğitilen tek yönlü LSTM modeli Türkçe testte <strong>0,423 F1</strong> alırken OPUS-MT çevirisi eklendiğinde <strong>0,756</strong>’ya (+33,3 puan), gerçek Türkçe yorumlar eklendiğinde <strong>0,883</strong>’e (+46,0 puan) sıçradı. Aynı satır sayısındaki kontrol deneyi (<code>D_KONTROL</code>, n=21.061) 0,860 TR F1 vererek kazancın veri büyüklüğünden değil dil çeşitliliğinden geldiğini doğruladı. Model karşılaştırmasında XLM-RoBERTa-base (278M parametre) en yüksek doğruluk üst sınırını (IMDB 0,912; RT 0,850; TR 0,898), TF-IDF+LR güçlü doğrusal sınırı (0,904; 0,809; 0,891), 1D-CNN ise en hızlı sinir ağı sonucunu (14,7 sn; TR 0,882) verdi. Mobil uygulamada nedensel <strong>Duygu Nabzı</strong> üretebilmek için %25 rastgele önek kesmeyle eğitilmiş tek yönlü LSTM’i seçtim (TR F1 0,877; IMDB 0,820; RT 0,760). Dynamic 8-bit TFLite nicemleme modeli 15,34 MB’tan <strong>4,22 MB</strong>’a (−%72,5) indirerek 1,269 ms/yorum gecikmeyle ve 300 örneklik testte sıfır F1 kaybıyla (0,8552) çalıştı.</p>
<p><strong>Çalıştırma ortamı:</strong> Bu rapordaki tüm nihai deney metrikleri ve grafikler 23 Aralık 2026 tarihinde Google Colab Pro GPU ortamında (TensorFlow 2.22.0, Keras 3.15.1, GPU:0, <code>SEED=42</code>, <code>FAST_DEBUG=False</code>) baştan sona çalıştırılmış <code>Film_Nabzi_23_12_26_Yorumlu.ipynb</code> not defterinden ve <code>results.json</code> çıktısından alınmıştır.</p>

<!-- ==================== 1. GİRİŞ ==================== -->
<h2>1. Giriş ve Problemin Tanımı</h2>
<p>Duygu analizi, metnin olumlu ya da olumsuz bir tutum taşıyıp taşımadığını otomatik olarak belirleme problemidir. Film yorumları tek kelimelik YouTube tepkilerinden yüzlerce kelimelik IMDB incelemelerine kadar geniş bir uzunluk aralığına sahiptir. Bunun yanında “hiç fena değil” gibi olumsuzluklar, “ama” ile yön değiştiren cümleler, emojiler ve ironik övgüler basit kelime sayma yaklaşımlarını yanıltır.</p>
<p>Bana atanan Proje 5, IMDB veri setiyle Embedding + LSTM kullanarak film yorumlarının sınıflandırılmasını ve <strong>metin uzunluğunun başarıya etkisinin incelenmesini</strong> istiyordu. Hocanın sözlü istekleri doğrultusunda kapsamı Türkçe ve İngilizce birlikte çalışacak şekilde genişlettim, bir YouTube bağlantısından yorum çekip özetleyen modül ekledim, internetsiz çalışan bir Flutter Android uygulaması geliştirdim ve özgün katkı olarak yorumun kelime kelime olasılık akışını çizen <strong>Duygu Nabzı</strong> ile kararın kaçıncı kelimede oturduğunu ölçen <strong>Erken Karar Deneyi</strong>ni tasarladım.</p>
<p>Projede şu altı araştırma sorusunu yanıtladım:</p>
<ol>
  <li>Yalnızca İngilizce IMDB ile eğitilen bir LSTM kısa İngilizce (Rotten Tomatoes) ve Türkçe yorumlarda ne kadar başarılı olur?</li>
  <li>Veri genişletmenin katkısı satır sayısının artmasından mı, yoksa dil ve kaynak çeşitliliğinden mi kaynaklanır?</li>
  <li>Tek yönlü LSTM; BiLSTM, GRU, 1D-CNN, TF-IDF + Lojistik Regresyon ve XLM-RoBERTa-base karşısında hız ve doğruluk dengesini nerede kurar?</li>
  <li>Yorumun kendi uzunluğu, <code>max_len</code> sınırı ve kesme yönü (<code>post</code> vs <code>pre</code>) performansı nasıl değiştirir?</li>
  <li>Model kararını kaçıncı kelimede sabitler ve yazım hatası ya da Türkçe karakter kaybı F1 skorunu ne kadar düşürür?</li>
  <li>Tek yönlü LSTM modeli telefonda, tamamen internetsiz ve Keras çıktılarıyla sayısal parite içinde çalışabilir mi?</li>
</ol>

<!-- ==================== 2. VERİ SETİ ==================== -->
<h2>2. Veri Seti ve Genişletme</h2>
<p>Yalnızca mevcut veriye sentetik artırma uygulamak bağımsız yeni veri toplamakla eşdeğer olmadığından IMDB’yi bir kısa İngilizce ve üç gerçek Türkçe film yorum kaynağıyla genişlettim. İroni etkisini sınamak için ayrıca iki açık tweet ironi seti ekledim.</p>

<h3>2.1 Kaynaklar ve lisans durumu</h3>
<div class="tbl-cap">Tablo 1. Projede kullanılan açık erişimli veri setleri ve çeviri modeli</div>
<table>
  <thead>
    <tr><th>Rol</th><th>Kaynak (Lisans)</th><th>Dil</th><th>Özellik</th><th class="num">Ham boyut</th></tr>
  </thead>
  <tbody>
    <tr><td>Başlangıç</td><td>IMDB Large Movie Review — Maas vd., 2011 (akademik)</td><td>EN</td><td>Uzun yorumlar (medyan 174 token)</td><td class="num">50.000</td></tr>
    <tr><td>Genişletme 1</td><td>Rotten Tomatoes — Pang ve Lee, 2005 (HF: unknown)</td><td>EN</td><td>Kısa eleştiriler (medyan 18,5 token)</td><td class="num">10.662</td></tr>
    <tr><td>Genişletme 2</td><td>TFLai Beyazperde Türkçe (CC0-1.0)</td><td>TR</td><td>0,5–5,0 yıldız puanlı yorumlar</td><td class="num">83.227</td></tr>
    <tr><td>Genişletme 3</td><td>Beyazperde Top-300 — Altinok, 2023 (CC-BY-SA-4.0)</td><td>TR</td><td>Top 300 film, 0,5–5,0 yıldız</td><td class="num">4.380</td></tr>
    <tr><td>Genişletme 4</td><td>winvoker / HUMIR — Ucan vd., 2016 (CC-BY-SA-4.0)</td><td>TR</td><td>Film + otel karışık; sıkı film filtresi</td><td class="num">65.000</td></tr>
    <tr><td>İroni (TR)</td><td>IronyTR — Ozturk vd., 2021 (HF: unknown)</td><td>TR</td><td>İronik/normal tweet (validation)</td><td class="num">600</td></tr>
    <tr><td>İroni (EN)</td><td>SemEval-2018 Task 3 / tweet_eval (HF: unknown)</td><td>EN</td><td>İronik/normal tweet (eğitim+test)</td><td class="num">3.646</td></tr>
    <tr><td>Çeviri modeli</td><td>Helsinki-NLP/opus-mt-tc-big-en-tr (CC-BY-4.0)</td><td>EN→TR</td><td>Yalnızca eğitimden 6.000 IMDB çevirisi</td><td class="num">6.000</td></tr>
  </tbody>
</table>
<p>İlk denemede <code>Helsinki-NLP/opus-mt-en-tr</code> modeli HTTP 401 yetki hatası verdi; açık erişimli <code>opus-mt-tc-big-en-tr</code> modeline geçtim. Kartlarında lisans alanı boş görünen kaynaklara varsayımsal lisans atamadım; tamamı yalnızca akademik amaçlı kullanıldı.</p>

<h3>2.2 Veri kalitesi denetimi, çakışma temizliği ve çeviri kontrolü</h3>
<ol>
  <li><strong>IMDB ham denetimi:</strong> 50.000 yorum dengeliydi (25.000/25.000) ve eksik değer yoktu; ancak <strong>29.200 yorumda</strong> <code>&lt;br /&gt;</code> HTML etiketi, <strong>418 birebir tekrar</strong> ve eğitim–test arasında <strong>123 çakışma</strong> buldum (Şekil 1). Çakışmaları test kümesini koruyarak eğitimden sildim.</li>
  <li><strong>Türkçe yıldız eşiği:</strong> 0,5–2,0 yıldızı olumsuz (0), 4,0–5,0 yıldızı olumlu (1) etiketledim. Aradaki 2,5–3,9 bandı karışık olduğu için TFLai’de <strong>25.927</strong>, BP300’de <strong>896</strong> satırı ikili eğitimden çıkardım; tam 3,0 yıldızlı <strong>600 gerçek yorumu</strong> “kararsız” bandı sınaması için ayırdım.</li>
  <li><strong>HUMIR otel yorumu temizliği:</strong> Colab çalıştırmasında 65.000 ham satırın <strong>9.889</strong> tanesinde otel kelimeleri (otel, oda, kahvaltı, resepsiyon vb.) yakalayıp dışladım; yalnızca film sözcüğü geçen <strong>42.148</strong> temiz satırı olumsuz sınıf dengelemesine aldım. (İlk yerel ön koşumda küçük anlık görüntü/regex farkıyla 9.919 / 42.324 çıkmıştı; rapordaki tüm metrikler Colab çıktısıyla tutarlıdır.)</li>
  <li><strong>Kaynaklar arası çakışma:</strong> Normalize edilmiş metinlerde TFLai–HUMIR arasında <strong>{fmt(ov['TFLai_vs_HUMIR'])}</strong>, TFLai–BP300 arasında <strong>{fmt(ov['TFLai_vs_BP300'])}</strong> ve BP300–HUMIR arasında <strong>{fmt(ov['BP300_vs_HUMIR'])}</strong> birebir tekrar saptayıp temizledim. IMDB–Rotten Tomatoes çakışması <strong>{fmt(ov['IMDB_vs_RottenTomatoes'])}</strong> çıktı.</li>
  <li><strong>OPUS-MT çeviri kalite kontrolü:</strong> 6.000 IMDB eğitim yorumunun GPU çevirisi 118,4 sn sürdü. Örnek tablosunu elle okuduğumda genel anlam korunurken bazı belirgin hatalar gördüm: <em>“good plot”</em> ifadesi <em>“iyi bir arsanın”</em>, <em>“patricia hunter”</em> özel ismi <em>“patricia avcı”</em> ve <em>“bettie page”</em> ise <em>“bettie sayfası”</em> olarak çevrilmişti. Bu nedenle makine çevirisini gerçek Türkçe test kümesine kesinlikle sokmadım.</li>
  <li><strong>Yalnızca eğitim artırması:</strong> Bölümleme kilitlendikten sonra yalnızca eğitimde 4.000 yazım hatası, 2.500 Türkçe karaktersiz kopya ve 18 kısa YouTube şablonu (toplam 6.518 satır) ürettim.</li>
</ol>

<div class="fig-row">
  <div class="fig"><img src="{f_s1_q}" alt="IMDB ham kalite özeti"><div class="fig-cap">Şekil 1. IMDB ham veride sınıf dengesi, HTML etiketi ve tekrarlar.</div></div>
  <div class="fig"><img src="{f_eda_cls}" alt="Kaynaklara göre sınıf dağılımı"><div class="fig-cap">Şekil 2. Genişletilmiş eğitim havuzunda kaynak bazlı sınıf dağılımı (HUMIR olumsuz sınıfı dengeler).</div></div>
</div>

<h3>2.3 Başlangıç ve genişletilmiş veri boyutları</h3>
<div class="tbl-cap">Tablo 2. Colab Pro GPU koşumundaki veri bölümü boyutları (tüm eğitim–test sızıntı kontrolleri: 0)</div>
<table>
  <thead>
    <tr><th>Veri bölümü / kaynak</th><th class="num">Satır sayısı</th><th>Dil ve rol</th></tr>
  </thead>
  <tbody>
    <tr><td>Başlangıç EN Eğitim (IMDB)</td><td class="num">{fmt(sc['Başlangıç EN Eğitim (IMDB)'])}</td><td>Uzun İngilizce film yorumları (orijinal)</td></tr>
    <tr><td>2. EN Eğitim (Rotten Tomatoes)</td><td class="num">{fmt(sc['2. EN Eğitim (Rotten Tomatoes)'])}</td><td>Kısa İngilizce eleştiriler (orijinal)</td></tr>
    <tr><td>Çeviri Eğitim (OPUS-MT EN→TR)</td><td class="num">{fmt(sc['Çeviri Eğitim (OPUS-MT TR)'])}</td><td>Yalnızca eğitimden, aynı <code>pair_id</code> ile</td></tr>
    <tr><td>Gerçek TR Eğitim (TFLai + BP300 + HUMIR)</td><td class="num">{fmt(sc['Gerçek TR Eğitim (TFLai+BP300+HUMIR)'])}</td><td>Dengelenmiş gerçek Türkçe yorumlar</td></tr>
    <tr><td>Yalnız Eğitim Artırma</td><td class="num">{fmt(sc['Yalnız Eğitim Artırma'])}</td><td>4.000 yazım hatası + 2.500 ASCII + 18 şablon</td></tr>
    <tr class="subrow"><td><strong>TOPLAM GENİŞLETİLMİŞ EĞİTİM</strong></td><td class="num"><strong>{fmt(sc['TOPLAM GENİŞLETİLMİŞ EĞİTİM'])}</strong></td><td><strong>Başlangıç IMDB’ye göre 3,77× artış</strong></td></tr>
    <tr><td>Kilitli Test: IMDB (Uzun EN)</td><td class="num">{fmt(sc['Kilitli Test: IMDB (Uzun EN)'])}</td><td>Gerçek, ort. 230,0 token (medyan 174,0)</td></tr>
    <tr><td>Kilitli Test: Rotten Tomatoes (Kısa EN)</td><td class="num">{fmt(sc['Kilitli Test: Rotten Tomatoes (Kısa EN)'])}</td><td>Gerçek, ort. 19,1 token (medyan 18,5)</td></tr>
    <tr><td>Kilitli Test: Beyazperde (Gerçek TR)</td><td class="num">{fmt(sc['Kilitli Test: Beyazperde (Gerçek TR)'])}</td><td>%100 yıldızlı gerçek TR, ort. 41,1 token (medyan 25,0)</td></tr>
  </tbody>
</table>

<div class="fig"><img src="{f_eda_len}" alt="Üç test kümesinin uzunluk yoğunluğu"><div class="fig-cap">Şekil 3. Sabit test kümelerinde temiz token uzunluğu yoğunluğu. <code>max_len=200</code> çizgisi IMDB’nin %40,8’ini keserken RT (%0,0) ve Türkçeyi (%2,0) neredeyse hiç kesmez.</div></div>

<!-- ==================== 3. ÖN İŞLEME ==================== -->
<h2>3. Veri Ön İşleme ve Tokenizasyon</h2>
<p>Telefon uygulamasında Python çalışmadığı için tüm ön işleme hattını Flutter/Dart tarafında birebir aynı kurallarla yeniden yazdım (<code>text_preprocess.py</code> ↔ <code>text_preprocessor.dart</code>). Adımlar: Unicode NFC, HTML/URL/<code>@kullanıcı</code> temizliği, dile göre küçük harfe çevirme, küçük harfli ASCII emoji dönüşümü (<code>emoji_thumbs_up</code>, <code>emoji_vomit</code> vb.), ikiden fazla tekrarlı harfleri ikiye indirme, <code>!</code>/<code>?</code> işaretlerini ayrı token yapma ve boşluk tekleme.</p>
<ul>
  <li><strong>Türkçe <code>I/ı</code> ve <code>İ/i</code> sorunu:</strong> Varsayılan Python <code>.lower()</code> çıktısı <code>'IŞIK'→'işik'</code> ve <code>'İYİ'→'i̇yi̇'</code> (birleşik nokta U+0307) üretiyordu. Türkçe güvenli dönüşümüm <code>'IŞIK'→'ışık'</code>, İngilizce dönüşümüm <code>'IMDB'→'imdb'</code> verdi. Emoji belirteçlerini küçültme <em>sonrasında</em> ve küçük ASCII harflerle üretmek <code>I→ı</code> bölünmesini tamamen engelledi.</li>
  <li><strong>Hafif dil tespitçi doğruluğu:</strong> Kural tabanlı tespitçim 500 İngilizce yorumda <strong>%99,8</strong>, 500 Türkçe yorumda <strong>%99,0</strong> doğruluk verdi; kalan az sayıdaki hata yabancı film ve oyuncu adı ağırlıklı cümlelerden kaynaklandı.</li>
  <li><strong>Kelime sözlüğü vs WordPiece (eklemeli dil etkisi):</strong> 30.000 kelimelik sözlük İngilizce IMDB’de <strong>%{fmt(oov['imdb_en'], 2)}</strong>, Rotten Tomatoes’ta <strong>%{fmt(oov['rt_en'], 2)}</strong> OOV üretirken Türkçe testte <strong>%{fmt(oov['tr'], 2)}</strong> OOV üretti. Aynı veride eğittiğim 16.000 parçalık WordPiece alt-kelime tokenizer Türkçe <code>[UNK]</code> oranını <strong>%{fmt(oov['wordpiece_16k_tr_unk'], 1)}</strong> seviyesine indirdi. Buna rağmen mobil uygulamada sıfır riskli Python–Dart eşlemesi için birincil TFLite modelinde 30.000’lik kelime sözlüğünü korudum.</li>
</ul>

<!-- ==================== 4. MODELLER ==================== -->
<h2>4. Kullanılan Derin Öğrenme Yöntemi ve Eğitim Ayarları</h2>
<p>Ana model olarak Embedding + tek yönlü LSTM mimarisini kurdum; çünkü tek yönlü ağ nedenseldir ve <strong>Duygu Nabzı</strong> için her kelimede yalnızca o ana kadar okunan metni görür. Kıyas amacıyla aynı gömme/çıkış katmanlarıyla BiLSTM, GRU ve 1D-CNN, ayrıca doğrusal TF-IDF+LR ve çok dilli XLM-RoBERTa-base ince ayarını eğittim.</p>

<div class="tbl-cap">Tablo 3. Ana tek yönlü Embedding + LSTM mimarisi (Colab Pro GPU yapılandırması)</div>
<table>
  <thead>
    <tr><th>Katman</th><th>Çıkış boyutu</th><th class="num">Parametre</th><th>Aktivasyon / görev</th></tr>
  </thead>
  <tbody>
    <tr><td>Input (<code>token_ids</code>)</td><td>(200)</td><td class="num">0</td><td><code>padding="post"</code>, <code>truncating="post"</code></td></tr>
    <tr><td>Embedding(30000, 128, <code>mask_zero=True</code>)</td><td>(200, 128)</td><td class="num">3.840.000</td><td>Öğrenilebilir vektörler (sıfırlar maskelenir)</td></tr>
    <tr><td>SpatialDropout1D(0,2)</td><td>(200, 128)</td><td class="num">0</td><td>Kanal bazlı düzenlileştirme (cuDNN uyumlu)</td></tr>
    <tr><td>LSTM(64)</td><td>(64)</td><td class="num">49.408</td><td>tanh; kapılar sigmoid; tek yönlü bağlam</td></tr>
    <tr><td>Dropout(0,3)</td><td>(64)</td><td class="num">0</td><td>Aşırı öğrenmeyi sınırlama</td></tr>
    <tr><td>Dense(1)</td><td>(1)</td><td class="num">65</td><td>Sigmoid (olumlu olasılığı)</td></tr>
    <tr class="subrow"><td><strong>Toplam</strong></td><td></td><td class="num"><strong>3.889.473</strong></td><td>Parametrelerin %98,7’si embedding katmanında</td></tr>
  </tbody>
</table>

<div class="tbl-cap">Tablo 4. Tüm mimarilerde ortak ve modele özgü eğitim hiperparametreleri</div>
<table>
  <thead>
    <tr><th>Model ailesi</th><th>Kayıp / Optimizer</th><th>LR / Batch / Epoch</th><th>Düzenlileştirme ve notlar</th></tr>
  </thead>
  <tbody>
    <tr><td>LSTM / BiLSTM / GRU / 1D-CNN</td><td>Binary cross-entropy / Adam</td><td><code>1e-3</code> / 128 / maks 8 (3. epoch’ta ES)</td><td><code>clipnorm=1,0</code>, <code>EarlyStopping(val_loss, patience=2, restore_best_weights)</code>, <code>SEED=42</code></td></tr>
    <tr><td>Nabız LSTM (mobil)</td><td>Binary cross-entropy / Adam</td><td><code>1e-3</code> / 128 / maks 8 (3. epoch’ta ES)</td><td>Eğitimde %25 rastgele önek kesme; TFLite’a aktarılan model</td></tr>
    <tr><td>TF-IDF + Lojistik Regresyon</td><td>Log-loss / L-BFGS</td><td>40.000 (1–2 gram), <code>sublinear_tf=True</code></td><td>Tüm 79.506 eğitim satırıyla tek aşama</td></tr>
    <tr><td>XLM-RoBERTa-base (MIT)</td><td>Cross-entropy / AdamW</td><td><code>2e-5</code> / 16 / 2 epoch, fp16</td><td>20.000 dengeli satır, <code>max_len=256</code>, weight decay 0,01</td></tr>
  </tbody>
</table>

<!-- ==================== 5. DENEYLER ==================== -->
<h2>5. Deneysel Çalışmalar ve Bulgular</h2>

<h3>5.1 Veri genişletme ve eşit-boyut kontrol deneyi (D1–D5 ve D_KONTROL)</h3>
<p>Aynı tek yönlü LSTM mimarisini beş artımlı veri düzeninde ve bir eşit-boyut kontrol deneyinde çalıştırdım (Tablo 5, Şekil 4). Yalnızca IMDB (<code>D1</code>) Türkçede <strong>0,4225</strong> F1 seviyesinde kaldı; kısa İngilizce (<code>D2</code>) Rotten Tomatoes’u +4,0 puan yükseltirken Türkçeyi 0,3808’e düşürdü. Sadece OPUS-MT makine çevirisi eklemek (<code>D3</code>) tek başına Türkçede <strong>+33,3 puanlık</strong> sıçrama sağladı (0,7558). Gerçek Türkçe kaynaklar eklendiğinde (<code>D4</code>) tüm testlerde en yüksek LSTM skoruna ulaştım (IMDB 0,8544; RT 0,7920; TR 0,8829). Gürültülü/artırılmış <code>D5</code> temiz testlerde yaklaşık 0,7 puanlık küçük bir ödünleşim yarattı; karşılığında yazım hatası direnci kazandırdı. Kritik olarak <code>D_KONTROL</code>, <code>D1</code> ile birebir aynı 21.061 satır sayısında Türkçe F1’i <strong>0,4225 → 0,8599 (+43,7 puan)</strong> taşıyarak başarının boyut artışından değil dil çeşitliliğinden geldiğini kanıtladı.</p>

<div class="tbl-cap">Tablo 5. Aynı tek yönlü LSTM ile veri genişletme ve eşit-boyut kontrol deneyi (Colab Pro GPU)</div>
<table class="wide">
  <colgroup><col style="width:36%"><col style="width:10%"><col style="width:11%"><col style="width:11%"><col style="width:11%"><col style="width:11%"><col style="width:10%"></colgroup>
  <thead>
    <tr><th>Deney düzeni</th><th class="num">Eğitim n</th><th class="num">IMDB F1</th><th class="num">RT F1</th><th class="num">TR F1</th><th class="num">TR Acc</th><th class="num">Süre (sn)</th></tr>
  </thead>
  <tbody>{lstm_ab_rows}</tbody>
</table>

<div class="fig"><img src="{f_gen}" alt="Veri genişletme ve kontrol deneyi grafiği"><div class="fig-cap">Şekil 4. D1–D5 veri genişletme kademeleri ve eşit boyutlu D_KONTROL deneyinde üç sabit test kümesinin F1 skorları.</div></div>

<h3>5.2 Model karşılaştırması</h3>
<p>Tablo 6 tüm 12 modeli ve deney varyantını aynı kilitli testlerde karşılaştırmaktadır. Yalnızca 20.000 satırla ince ayar yaptığım XLM-RoBERTa-base ön eğitimli çok dilli bilgisi sayesinde bütün testlerde birinci oldu; ancak 278 milyon parametre ve yorum başına 1,921 ms çıkarım süresiyle LSTM’den (0,083 ms) <strong>23 kat daha yavaştır</strong>. Doğrusal TF-IDF+LR, 40.000 n-gram ipucu sayesinde uzun IMDB yorumlarında sıfırdan eğitilen sinir ağlarını geride bıraktı (0,9038 vs 0,8482); fakat kelime sırasını görmediği için Duygu Nabzı üretemez. Sinir ağları arasında <code>1D-CNN</code> hem en hızlısı (14,7 sn) hem de Türkçe (0,8820) ile Rotten Tomatoes’ta (0,7899) en güçlü aday oldu. <code>BiLSTM</code> Türkçede <code>D5</code>’i yalnızca +0,24 puan geçti ve çift yönlü olduğu için canlı nabız üretemedi. Nabız için %25 rastgele önek kesmeyle eğittiğim <code>LSTM_nabiz_egitimli</code> modelinde dürüst bir bedel oluştu: IMDB 0,8482 → 0,8204 (−2,8 puan) ve RT 0,7805 → 0,7596 (−2,1 puan) düştü, buna karşılık Türkçe 0,8756 → 0,8765 korundu.</p>

<div class="tbl-cap">Tablo 6. Tüm modellerin aynı kilitli test kümelerindeki karşılaştırması (Colab Pro GPU)</div>
<table class="wide">
  <colgroup><col style="width:30%"><col style="width:9%"><col style="width:12%"><col style="width:9%"><col style="width:10%"><col style="width:10%"><col style="width:10%"><col style="width:10%"></colgroup>
  <thead>
    <tr><th>Model / deney</th><th class="num">Eğit. n</th><th class="num">Param./Öz.</th><th class="num">Süre (sn)</th><th class="num">ms/yorum</th><th class="num">IMDB F1</th><th class="num">RT F1</th><th class="num">TR F1</th></tr>
  </thead>
  <tbody>{master_rows}</tbody>
</table>

<div class="tbl-cap">Tablo 7. Üst sınır (XLM-R) ve mobil üretim (Nabız LSTM) modellerinin sınıf bazında metrikleri</div>
<table>
  <thead>
    <tr><th>Model / test / sınıf</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1-Score</th><th class="num">Destek (n)</th></tr>
  </thead>
  <tbody>{cls_rows}</tbody>
</table>

<h3>5.3 Metin uzunluğunun etkisi (zorunlu deney)</h3>
<p><strong>A) Modele verilen sınır (<code>max_len</code>, 3 tohum):</strong> 50, 100, 200, 300 ve 500 sınırlarında her ayarı 3 farklı tohumla (42, 123, 2024) tekrarladım (Tablo 8, Şekil 5). IMDB’de <code>max_len</code> 50’den 500’e çıktıkça kesilme oranı %97,8’den %8,2’ye düştü ve F1 <strong>0,7537 → 0,8652 (+11,2 puan)</strong> yükseldi; buna karşılık eğitim süresi 18,2 sn’den 57,4 sn’ye (3,15 kat) çıktı. Türkçede ise F1 <strong><code>max_len=200</code> sınırında zirve yaptı (0,8800±0,0015)</strong> ve 500’de 0,8770’e geriledi; çünkü Türkçe yorumların %97,9’u zaten 200 kelimenin altındadır ve gereksiz sıfır dolgusu öğrenmeyi zorlaştırır. İki dilli hız ve başarı dengesi için <code>max_len=200</code> en uygun seçimdir.</p>

<div class="tbl-cap">Tablo 8. max_len sınırına göre kesilme oranları, 3 tohum ortalama ± std F1 ve eğitim süresi</div>
<table class="wide">
  <colgroup><col style="width:9%"><col style="width:11%"><col style="width:10%"><col style="width:19%"><col style="width:12%"><col style="width:19%"><col style="width:10%"></colgroup>
  <thead>
    <tr><th class="num">max_len</th><th class="num">IMDB kes.</th><th class="num">TR kes.</th><th class="num">IMDB EN F1</th><th class="num">RT EN F1</th><th class="num">TR F1</th><th class="num">Süre (sn)</th></tr>
  </thead>
  <tbody>{len_a_rows}</tbody>
</table>

<div class="fig"><img src="{f_len_a}" alt="max_len 3 tohum deneyi grafiği"><div class="fig-cap">Şekil 5. <code>max_len</code> sınırına göre üç sabit testte LSTM F1 değişimi (3 tohum ortalaması ve standart sapması).</div></div>

<p><strong>B) Yorumun kendi uzunluğu (LSTM vs XLM-RoBERTa) ve C) Kesme yönü:</strong> Tablo 9’da görüldüğü gibi IMDB’de yorumlar 300 kelimeyi geçtiğinde LSTM F1 skoru <strong>0,8865 → 0,7771 (−10,9 puan)</strong> düşerken XLM-RoBERTa 0,8537 ile farkı +7,7 puana açıyor; çünkü öz-dikkat mekanizması uzak kelimeleri LSTM’in tek gizli durum darboğazından daha iyi birleştirir. Türkçede orta uzunluk (21–60 kelime) iki modelde de en iyi gruptur; çok kısa YouTube benzeri yorumlarda bağlam azalır. Kesme yönünde ise (Tablo 10) sert <code>100</code> sınırında sonu korumak (<code>pre</code>) IMDB’de +1,38 puan daha iyiyken, üretim sınırı <strong><code>200</code>’de <code>post</code> üç testin tamamında <code>pre</code>’yi geçti</strong>.</p>

<div class="tbl-cap">Tablo 9. Yorum uzunluğu gruplarına göre LSTM (D5) ve XLM-RoBERTa F1 karşılaştırması</div>
<table>
  <thead>
    <tr><th>Kaynak ve uzunluk grubu</th><th class="num">n</th><th class="num">LSTM F1</th><th class="num">XLM-R F1</th><th class="num">Fark (XLM-R − LSTM)</th></tr>
  </thead>
  <tbody>{bucket_rows}</tbody>
</table>

<div class="tbl-cap">Tablo 10. Kesme yönü deneyi: yorumun başı (<code>post</code>) mı, sonu (<code>pre</code>) mı?</div>
<table>
  <thead>
    <tr><th class="num">max_len</th><th>Yön</th><th class="num">IMDB EN F1</th><th class="num">RT EN F1</th><th class="num">TR F1</th></tr>
  </thead>
  <tbody>{trunc_rows}</tbody>
</table>

<h3>5.4 Özgün katkılar: Duygu Nabzı, Erken Karar, Türkçe öğrenme eğrisi ve yazım hatası</h3>
<div class="tbl-cap">Tablo 11. Projedeki özgün katkılar: hocanın isteği, benim eklediğim ve gerçek GPU bulguları</div>
<table>
  <thead>
    <tr><th>Katkı</th><th>Hocanın istediği</th><th>Benim eklediğim</th><th>Neden ekledim?</th><th>Gerçek bulgu</th></tr>
  </thead>
  <tbody>
    <tr><td><strong>Duygu Nabzı</strong></td><td>Olumlu/olumsuz sınıf</td><td>İlk 1..n kelimede olasılık çizgisi + %25 rastgele kesme</td><td>Dönemeçli yorumları (“sıkıcı… ama harika”) canlı göstermek</td><td>Sıkıcı (0,102) → harika (0,628) → izleyin (0,870); IMDB bedeli −2,8 puan</td></tr>
    <tr><td><strong>Erken Karar</strong></td><td>Metin uzunluğu analizi</td><td>Kararın sabitlendiği kelimeyi ölçme (n=200/dil)</td><td>Kısa TR/YouTube ve uzun IMDB’yi aynı eksende kıyaslamak</td><td>Medyan: TR <strong>3,0</strong> (%14,3), RT <strong>5,5</strong> (%33,3), IMDB <strong>13,5</strong> (%35,0)</td></tr>
    <tr><td><strong>HUMIR denetimi</strong></td><td>Veri genişletme</td><td>3 TR kaynak kıyası, otel temizliği ve çakışma testi</td><td>Alan kayması ve sızıntıyı önlemek</td><td>9.889 otel satırı ve 10.333 TFLai–HUMIR tekrarı temizlendi</td></tr>
    <tr><td><strong>TR öğrenme eğrisi</strong></td><td>İki dilli eğitim</td><td>Sabit EN’e 0, 500, 1.000, 5.000, 10.000 gerçek TR ekleme</td><td>Kazancın kaç yorumdan sonra yavaşladığını bulmak</td><td>0→0,455; 500→<strong>0,779 (+32,4)</strong>; 1k→0,801; 5k→0,836; 10k→0,854</td></tr>
    <tr><td><strong>Yazım hatası</strong></td><td>Türkçe sorunları</td><td>%0–%20 hata + Türkçe karaktersiz (ASCII) test</td><td>YouTube tarzı gürültüye direnci ölçmek</td><td>TR %20: −1,14 puan; <strong>ASCII: −1,53 puan</strong> (daha zararlı!)</td></tr>
    <tr><td><strong>Mobil &amp; Lab</strong></td><td>Android APK</td><td><code>LastValidStep</code> TFLite + Modeli Kandır + Kelimeyi Değiştir</td><td>Uçak modunda sıfır sapmalı etkileşimli demo</td><td><strong>4,22 MB</strong> (−%72,5), 1,269 ms, maks fark 0,00112</td></tr>
  </tbody>
</table>

<p>Gerçek GPU Duygu Nabzı örneğinde (Şekil 6) cümle <em>“{esc(sp['text'])}”</em> dizisi şu olasılıkları üretti: <code>{pulse_pairs}</code>. İlk iki kelimede nötre yakın (0,52–0,62) başlayan skor, “sıkıcı” kelimesinde <strong>0,102</strong>’ye düşüp “ama oyunculuk ve sonu” boyunca düşük bekliyor; kırılma “harika” kelimesinde (<strong>0,628</strong>) geliyor ve “izleyin” ile <strong>0,870</strong>’te kapanıyor. Erken Karar deneyinde (n=200/kaynak) olumlu/olumsuz medyan sabitlenme Türkçe’de 2,0/3,5, Rotten Tomatoes’ta 5,0/6,0 ve IMDB’de 14,0/13,0 kelime çıktı.</p>

<div class="fig"><img src="{f_pulse}" alt="Gerçek GPU Duygu Nabzı grafiği"><div class="fig-cap">Şekil 6. Nabız eğitimli LSTM ile örnek Türkçe yorumun kelime kelime olumlu olasılık akışı.</div></div>

<div class="fig-row">
  <div class="fig"><img src="{f_trc}" alt="Türkçe öğrenme eğrisi"><div class="fig-cap">Şekil 7. Türkçe öğrenme eğrisi (XLM-R yatay çizgisi tam 20k referansıdır; adım adım tarama zaman bütçesi nedeniyle yapılmadı).</div></div>
  <div class="fig"><img src="{f_typo}" alt="Yazım hatası dayanıklılığı"><div class="fig-cap">Şekil 8. Rastgele yazım hatası ve Türkçe karakter kaldırma altında LSTM F1 değişimi.</div></div>
</div>

<h3>5.5 Aşırı öğrenme, kararsız eşiği ve ironi deneyi</h3>
<p>Şekil 9’da üç tekrarlı mimaride de 1–2. epoch sonrası açık aşırı öğrenme (overfitting) görülüyor: eğitim doğruluğu %92–94’e çıkarken doğrulama kaybı yükseliyor (LSTM: 0,2937 → 0,3528; BiLSTM: 0,2842 → 0,3907; GRU: 0,2955 → 0,3261). <code>EarlyStopping(restore_best_weights=True)</code> ilk epoch’lardaki en iyi ağırlıkları korudu. Karışıklık matrislerinde (Şekil 10) Nabız LSTM Türkçede dengeliyken (325 yanlış pozitif / 296 yanlış negatif) IMDB’de olumsuz tarafa temkinli kalıyor (1.140 YP / 2.994 YN; kesilmenin etkisi).</p>

<div class="fig-row">
  <div class="fig"><img src="{f_lc}" alt="GPU öğrenme eğrileri"><div class="fig-cap">Şekil 9. LSTM, BiLSTM ve GRU eğitim/doğrulama kayıp ve doğruluk eğrileri.</div></div>
  <div class="fig"><img src="{f_cm}" alt="Karışıklık matrisleri"><div class="fig-cap">Şekil 10. Nabız LSTM karışıklık matrisleri: IMDB (EN) ve Beyazperde (TR).</div></div>
</div>

<p><strong>Kararsız eşiği ve 3,0 yıldızlı gerçek yorumlar:</strong> Test setinde eşik seçmekten kaçınarak doğrulama kümesinde tarama yaptım (Tablo 12). Seçtiğim <strong>[0,40 – 0,60]</strong> bandı yorumların %93,85’inde karar verip doğruluğu 0,8759’dan <strong>0,8982</strong>’ye (+2,23 puan) yükseltti. Dışarıda bırakılan 597 boş olmayan gerçek 3,0 yıldızlı Türkçe yorumda (3 boş satır cuDNN maske hatası vermemesi için temizlendi) modelin çıktısı <strong>%{fmt(amb['pct_olumlu_>=06'], 2)}</strong> olumlu, <strong>%{fmt(amb['pct_olumsuz_<=04'], 2)}</strong> olumsuz ve <strong>%{fmt(amb['pct_kararsiz_04_06'], 2)}</strong> kararsız olarak neredeyse simetrik bölündü.</p>

<div class="tbl-cap">Tablo 12. Doğrulama kümesinde kararsız bandına göre kapsama–doğruluk dengesi (Nabız LSTM)</div>
<table>
  <thead>
    <tr><th class="num">Kararsız bandı</th><th class="num">Kapsama</th><th class="num">Karar verilenlerde doğruluk</th></tr>
  </thead>
  <tbody>{unc_rows}</tbody>
</table>

<p><strong>Yardımcı ironi çıktısı (olumsuz bulgu):</strong> İroni tespitini ikinci çıktı (multi-task auxiliary head) olarak eklediğimde Türkçe duygu F1 <strong>0,8756 → {fmt(mt_ir['tr_test_sent']['f1'], 4)} (−2,0 puan)</strong> geriledi; İngilizce duygu F1 {fmt(mt_ir['en_test_sent']['f1'], 4)} oldu. İroni F1 skorları ise tweet alanından film yorumlarına aktarım zayıflığı nedeniyle düşük kaldı (SemEval EN: <strong>{fmt(mt_ir['semeval_irony_en_test']['f1'], 4)}</strong>; IronyTR: <strong>{fmt(mt_ir['ironytr_tr_test']['f1'], 4)}</strong>). Bu dürüst negatif sonuç nedeniyle yardımcı başlığı mobil modele almadım.</p>

<h3>5.6 Zor yorumlar ve hata analizi</h3>
<p>Kilitli test kümelerindeki kural tabanlı zor alt kümelerde (Tablo 13) en zor kategori İngilizce olumsuzluk (F1 <strong>0,6733</strong>), en başarılı kategori Türkçe emoji (F1 <strong>0,8943</strong>) oldu. Tablo 14’te Nabız LSTM’in en yüksek güvenle yaptığı 20 temiz hata yer almaktadır (orijinal listedeki 1 Türkçe yorum ağır küfür içerdiği için rapordan hariç tutulup sonraki örnek alınmıştır). Hatalar üç ana kümede toplanmaktadır: (1) Türkçe kaynakta kullanıcının açıkça olumlu yorum yazıp yanlışlıkla düşük yıldız verdiği etiket gürültüsü (ör. #2, #3, #7), (2) <em>“konu güzel ama senaryo vasat”</em> gibi karışık duygular (#6, #17) ve (3) 200 token sınırını aşan 411–999 kelimelik uzun IMDB incelemeleri (#13, #16, #19, #20).</p>

<div class="tbl-cap">Tablo 13. Gerçek zor yorumlar test alt kümeleri (Colab Pro GPU — D5 LSTM)</div>
<table>
  <thead>
    <tr><th>Dil ve zorluk türü</th><th class="num">n</th><th class="num">Acc</th><th class="num">Precision</th><th class="num">Recall</th><th class="num">F1-Score</th></tr>
  </thead>
  <tbody>{hr_rows}</tbody>
</table>

<div class="tbl-cap">Tablo 14. En yüksek güvenli 20 gerçek yanlış tahmin (Nabız LSTM — 1 küfürlü satır çıkarıldı)</div>
<table>
  <thead>
    <tr><th class="num">#</th><th>Dil</th><th class="num">Gerçek→Tahm.</th><th class="num">P(+)</th><th class="num">Token</th><th>Metin kesiti</th></tr>
  </thead>
  <tbody>{err_rows}</tbody>
</table>

<!-- ==================== 6. YOUTUBE VE MOBİL ==================== -->
<h2>6. YouTube Yorum Analizi ve Mobil Uygulama: Film Nabzı</h2>

<h3>6.1 Anahtarsız YouTube modülü ve canlı test</h3>
<p>Kullanıcının <code>watch</code>, <code>youtu.be</code> veya <code>shorts</code> bağlantısını yapıştırabilmesi için API anahtarı istemeyen <code>youtube-comment-downloader</code> (MIT) modülünü (<code>src/youtube_analyzer.py</code>) yazdım. YouTube Kullanım Şartları Bölüm 4 kısıtları nedeniyle bu yol yalnızca akademik prototiptir; resmi kullanım için ortam değişkeninden anahtar okuyan ayrı bir YouTube Data API v3 modülü (<code>src/youtube_data_api.py</code>) de depoda yer alır (hiçbir anahtar saklanmamıştır). Colab canlı testinde <em>Inception</em> fragmanından çektiğim 30 yorumun <strong>8’i olumlu (≥0,6), 14’ü kararsız (%46,7) ve 8’i olumsuz (≤0,4)</strong> çıktı; kısa ve esprili YouTube akışında kararsız bandının değeri netleşti. Sunumda uçak modunda göstermek için 4 fragman önbelleğe alındı (<em>Inception</em> 119, <em>Interstellar</em> 120, <em>Ayla</em> 52, <em>G.O.R.A.</em> 6 temiz yorum).</p>

<h3>6.2 TFLite (LiteRT) küçültme ve Keras–TFLite paritesi</h3>
<p>Standart TFLite dönüştürücüsü <code>mask_zero=True</code> döngüsünü doğrudan desteklemediği için tek yönlü LSTM ağırlıklarını <code>return_sequences=True, unroll=True</code> kopyasına aktarıp son geçerli adımı seçen <code>LastValidStep</code> katmanını yazdım. Colab GPU modelinde maskesiz mobil Keras ile maskeli model arasındaki maksimum fark yalnızca <strong>0,00000027</strong> çıktı. Tablo 15’te görüldüğü gibi dynamic 8-bit nicemleme boyutu 15,34 MB’tan <strong>4,22 MB’a (−%72,5)</strong> indirdi, gecikmeyi <strong>2,45 kat</strong> hızlandırdı ve 300 dengeli örnekte sıfır kayıp verdi.</p>

<div class="tbl-cap">Tablo 15. Colab Pro GPU (30k sözlük, 128 emb, 64 LSTM) TFLite dönüşüm karşılaştırması</div>
<table>
  <thead>
    <tr><th>TFLite sürümü</th><th class="num">Boyut</th><th class="num">Gecikme / yorum</th><th class="num">Maks Keras farkı</th><th class="num">300 örn. Acc</th><th class="num">300 örn. F1</th></tr>
  </thead>
  <tbody>{tfl_rows}</tbody>
</table>

<p><strong>25 yorumluk uygulama parite testi:</strong> Keras ve dynamic TFLite çıktıları arasındaki en büyük mutlak fark <strong>{fmt(max_par_diff, 5)}</strong> çıktı. <code>IŞIK</code>, <code>İYİ</code>, <code>cok guzel</code> ve <code>Hiç fena değilmiş</code> örnekleri doğru işlendi. İki dürüst başarısızlık öne çıktı: <em>“Harika film 🤮”</em> (0,88025) ve <em>“Amazing masterpiece 😴🤮”</em> (0,85521) ironik emoji çatışmasını kaçırdı; <em>“İlk başta sıkıcı sandım ama sonu efsaneydi 👏”</em> (0,26995) tek cümlelik zıtlıkta erken olumsuz kelimelerin etkisinde kaldı.</p>

<h3>6.3 Flutter Android uygulaması ve APK derleme hattı</h3>
<p>Uygulama <code>tflite_flutter_gdx_plus</code> ve <code>text_preprocessor.dart</code> ile tamamen internetsiz çalışır (5/5 Dart birim testi geçti). Beş sekme içerir: Ana ekran, Yorum analizi (animasyonlu Duygu Nabzı, etkili kelimeler, ironi uyarısı), YouTube analizi (canlı/kayıtlı videolar, filtre, film karnesi), Lab (<em>Modeli Kandır</em> ve <em>Kelimeyi Değiştir</em>) ve Geçmiş/Hakkında (açık/koyu tema). Bu sanal makinede Maven Central HTTP 429 hız sınırı nedeniyle APK yerelde derlenemediğinden anahtarsız GitHub Actions iş akışı (<code>.github/workflows/build_apk.yml</code>) ile otomatik imzalı release APK üretimi kurulmuştur.</p>

<!-- ==================== 7. SONUÇ ==================== -->
<h2>7. Sonuç, Sorunlar ve Değerlendirme</h2>
<ol>
  <li><strong>Veri genişletme belirleyicidir:</strong> Yalnızca IMDB’den D4’e geçince Türkçe F1 0,423 → 0,883 (+46,0 puan), aynı satır sayısındaki <code>D_KONTROL</code> deneyinde 0,423 → 0,860 (+43,7 puan) arttı.</li>
  <li><strong>Metin uzunluğu darboğazı gerçektir:</strong> Uzun IMDB yorumlarında (&gt;300 token) LSTM F1 0,777’ye düşerken XLM-RoBERTa 0,854 alır. İki dilli denge için <code>max_len=200</code> ve <code>post</code> kesme en iyi seçenektir.</li>
  <li><strong>Olumsuz ve dürüst bulgular değerlidir:</strong> Tweet tabanlı yardımcı ironi başlığı TR duygu F1’i −2,0 puan düşürdüğü için devre dışı bırakıldı; rastgele önek kesme eğitimi IMDB’de −2,8 puan bedel ödedi; TF-IDF+LR uzun IMDB’de sıfırdan eğitilen LSTM’i geçti.</li>
  <li><strong>Hafif çevrimdışı çözüm:</strong> 4,22 MB dynamic TFLite modeli 1,269 ms/yorum gecikme ve 0,00112 maksimum parite farkıyla internetsiz mobil deneyimi sağladı.</li>
</ol>

<div class="tbl-cap">Tablo 16. Proje boyunca karşılaşılan başlıca teknik sorunlar ve çözümleri</div>
<table>
  <thead>
    <tr><th>Sorun</th><th>Çözüm</th></tr>
  </thead>
  <tbody>
    <tr><td>HUMIR içinde 9.889 otel yorumunun film verisine karışması</td><td>Otel kelimeli satırlar dışlandı, film kelimesi şartı kondu</td></tr>
    <tr><td>Kaynaklar arası tekrarlar (TFLai–HUMIR: 10.333) ve IMDB 123 çakışma</td><td>Bölümleme öncesi normalize metin + önek anahtarı temizliği</td></tr>
    <tr><td><code>opus-mt-en-tr</code> HTTP 401 hatası</td><td>Açık erişimli <code>opus-mt-tc-big-en-tr</code> (CC-BY-4.0) kullanıldı</td></tr>
    <tr><td>Colab’da 3 boş 3-yıldızlı yorumun cuDNN maske hatası vermesi</td><td>Tahmin öncesi boş <code>clean_text</code> satırları filtrelendi</td></tr>
    <tr><td>Türkçe küçültmede emoji belirtecinin <code>I→ı</code> ile bölünmesi</td><td>Küçük ASCII belirteçler küçültmeden sonra üretildi</td></tr>
    <tr><td><code>mask_zero=True</code> LSTM’in TFLite dönüşümünde desteklenmemesi</td><td><code>LastValidStep</code> + <code>unroll=True</code> (fark 0,00000027)</td></tr>
    <tr><td>VM içinde Gradle/Maven HTTP 429 APK derleme engeli</td><td>Anahtarsız GitHub Actions release APK iş akışı kuruldu</td></tr>
  </tbody>
</table>

<p><strong>Sınırlılıklar ve gelecek çalışma:</strong> (1) Türkçe testte kelime sözlüğünün %14,89 OOV üretmesi nedeniyle WordPiece (16k, %0,0 <code>[UNK]</code>) tabanlı bir TFLite tokenizer en güçlü sonraki adımdır. (2) Yıldız puanı kaynaklı etiket gürültüsü ve HUMIR’de film kimliği olmaması nedeniyle ileride elle denetlenmiş film bazlı alt set yararlı olacaktır. (3) Türkçe öğrenme eğrisinde XLM-RoBERTa yalnızca tam 20k referansı olarak çalışılmıştır. (4) İroni ve emoji çatışması için film alanına özgü etiketli veri gereklidir.</p>

<!-- ==================== 8. YZ BEYANI ==================== -->
<h2>8. Yapay Zekâ Araçlarının Kullanımı</h2>
<p>Ödev kuralları gereği belirtiyorum: Projenin planlanmasında, veri kalitesi ve çakışma betiklerinin hazırlanmasında, Colab Pro not defterinin ve Flutter arayüzünün geliştirilmesinde, cuDNN/TFLite hata ayıklamasında ve bu raporun düzenlenmesinde yapay zekâ kodlama asistanından (Antigravity) yararlandım. Veri lisanslarının kontrolü, mimari kararlar, Colab Pro GPU çalıştırmasının yürütülmesi, sonuçların yorumlanması ve sözlü savunma sorumluluğu bana (Sude Demiroğlu) aittir. Bu rapordaki tüm deneysel sayılar gerçek çalıştırılmış kod çıktılarından alınmış, başarısız veya olumsuz sonuçlar dürüstçe raporlanmıştır.</p>

<!-- ==================== 9. KAYNAKÇA ==================== -->
<h2>9. Kaynakça</h2>
<ul class="ref-list">
  <li>[1] Maas, A. L. vd. (2011). Learning Word Vectors for Sentiment Analysis. <em>ACL-HLT 2011</em>. https://huggingface.co/datasets/stanfordnlp/imdb</li>
  <li>[2] Pang, B. ve Lee, L. (2005). Seeing Stars: Exploiting Class Relationships for Sentiment Categorization. <em>ACL 2005</em>. https://huggingface.co/datasets/cornell-movie-review-data/rotten_tomatoes</li>
  <li>[3] TFLai / Keskin, M. Turkish Movie Sentiment Analysis Dataset (CC0-1.0). https://huggingface.co/datasets/TFLai/turkish_movie_sentiment</li>
  <li>[4] Altinok, D. (2023). A Diverse Set of Freely Available Linguistic Resources for Turkish. <em>ACL 2023</em> (CC-BY-SA-4.0). https://huggingface.co/datasets/turkish-nlp-suite/beyazperde-top-300-movie-reviews</li>
  <li>[5] Ucan, A. vd. (2016). HUMIR Turkish Sentiment Analysis Dataset (CC-BY-SA-4.0). https://huggingface.co/datasets/winvoker/turkish-sentiment-analysis-dataset</li>
  <li>[6] Ozturk, A. U., Cemek, Y. ve Karagoz, P. (2021). IronyTR: Irony Detection in Turkish Informal Texts. <em>IJIIT</em> 17(4). https://huggingface.co/datasets/mcemilg/IronyTR</li>
  <li>[7] Van Hee, C., Lefever, E. ve Hoste, V. (2018). SemEval-2018 Task 3: Irony Detection in English Tweets. https://huggingface.co/datasets/cardiffnlp/tweet_eval</li>
  <li>[8] Tiedemann, J. ve Thottingal, S. (2020). OPUS-MT – Building open translation services for the World. <em>EAMT 2020</em> (CC-BY-4.0). https://huggingface.co/Helsinki-NLP/opus-mt-tc-big-en-tr</li>
  <li>[9] Bouman, E. youtube-comment-downloader (MIT). https://github.com/egbertbouman/youtube-comment-downloader</li>
  <li>[10] Hochreiter, S. ve Schmidhuber, J. (1997). Long Short-Term Memory. <em>Neural Computation</em>, 9(8), 1735–1780.</li>
  <li>[11] Cho, K. vd. (2014). Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation. <em>EMNLP 2014</em>.</li>
  <li>[12] Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. <em>EMNLP 2014</em>.</li>
  <li>[13] Conneau, A. vd. (2020). Unsupervised Cross-lingual Representation Learning at Scale (XLM-RoBERTa). <em>ACL 2020</em>. https://huggingface.co/FacebookAI/xlm-roberta-base</li>
  <li>[14] Kingma, D. P. ve Ba, J. (2015). Adam: A Method for Stochastic Optimization. <em>ICLR 2015</em>.</li>
  <li>[15] Srivastava, N. vd. (2014). Dropout: A Simple Way to Prevent Neural Networks from Overfitting. <em>JMLR</em>, 15(1), 1929–1958.</li>
</ul>
<p class="small"><strong>Yazılımlar:</strong> Google Colab Pro (GPU:0), TensorFlow 2.22.0 / Keras 3.15.1 / TensorFlow Lite, PyTorch, Hugging Face datasets / transformers / tokenizers, scikit-learn, Flutter 3.50 / tflite_flutter_gdx_plus, WeasyPrint. Proje deposu: https://github.com/demiroglusude715-beep/film-nabzi-final</p>

</body></html>"""

    OUT_HTML.write_text(html, encoding="utf-8")
    doc = weasyprint.HTML(string=html, base_url=str(ROOT)).render()
    doc.write_pdf(str(OUT_PDF))
    pages = len(doc.pages)
    print(f"PDF generated: {OUT_PDF} ({pages} pages, {OUT_PDF.stat().st_size / 1024:.1f} KB)")
    if not (8 <= pages <= 15):
        print(f"WARNING: page count {pages} outside 8-15 range!")


if __name__ == "__main__":
    main()
