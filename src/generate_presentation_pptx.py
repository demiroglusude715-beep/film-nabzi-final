"""Generate the 17-slide Film Nabzı PPTX presentation using 100% real Colab Pro GPU
results and charts (`data/processed/colab_results.json`, `figures/*.png`).

Airy editorial pacing: dark navy #142338 cover & closing, warm #F7F6F2 paper,
01-04 pill tracker, bold conclusion-first titles, big hero numbers, real GPU plots,
token chips, phone screen wireframes, and natural first-person Turkish speaker notes.
Zero `[DOLDURULACAK]` placeholders.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

ROOT = Path(__file__).resolve().parent.parent
PROC = ROOT / "data" / "processed"
FIG = ROOT / "figures"
SL_FIG = ROOT / "figures" / "slides"
SL_FIG.mkdir(parents=True, exist_ok=True)
OUT_PPTX = ROOT / "presentation" / "Film_Nabzi_Sunum.pptx"
OUT_PPTX.parent.mkdir(parents=True, exist_ok=True)

# Warm editorial palette
BG_PAPER = RGBColor(0xF7, 0xF6, 0xF2)
BG_DARK = RGBColor(0x14, 0x23, 0x38)
CARD = RGBColor(0xFF, 0xFF, 0xFF)
CARD_LINE = RGBColor(0xE0, 0xDE, 0xD5)
PILL_IDLE = RGBColor(0xE7, 0xE6, 0xE1)
NAVY = RGBColor(0x1F, 0x4E, 0x79)
BLUE = RGBColor(0x2F, 0x7D, 0xE1)
LIGHT_BLUE = RGBColor(0xE8, 0xF1, 0xFC)
TEAL = RGBColor(0x2B, 0x7A, 0x78)
LIGHT_TEAL = RGBColor(0xE6, 0xF4, 0xF3)
CRIMSON = RGBColor(0xC0, 0x39, 0x4B)
LIGHT_RED = RGBColor(0xFB, 0xEB, 0xED)
AMBER = RGBColor(0xC9, 0x7A, 0x16)
LIGHT_AMBER = RGBColor(0xFD, 0xF3, 0xE3)
INK = RGBColor(0x18, 0x20, 0x2C)
MUTED = RGBColor(0x5C, 0x66, 0x72)
LIGHT_TXT = RGBColor(0xC9, 0xD1, 0xDC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

FONT_NAME = "Calibri"

HEX_BG = "#F7F6F2"
HEX_NAVY = "#1F4E79"
HEX_BLUE = "#2F7DE1"
HEX_TEAL = "#2B7A78"
HEX_AMBER = "#C97A16"
HEX_CRIMSON = "#C0394B"
HEX_INK = "#18202C"
HEX_MUTED = "#5C6672"


def load_json(name: str) -> Any:
    p = PROC / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def fmt(v: Any, digits: int = 3) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.{digits}f}".replace(".", ",")
    if isinstance(v, int):
        return f"{v:,}".replace(",", ".")
    return str(v)


def set_bg(slide, color: RGBColor) -> None:
    fill = slide.background.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, x, y, w, h, fill: RGBColor, line: Optional[RGBColor] = None,
             rounded: bool = False, radius: float = 0.08, line_pt: float = 0.75):
    sh = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Inches(x), Inches(y), Inches(w), Inches(h),
    )
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line
        sh.line.width = Pt(line_pt)
    if rounded:
        try:
            sh.adjustments[0] = radius
        except Exception:
            pass
    sh.shadow.inherit = False
    return sh


def add_text(slide, x, y, w, h, text: str, size: float = 13, bold: bool = False,
             italic: bool = False, color: RGBColor = INK, align=PP_ALIGN.LEFT,
             anchor=MSO_ANCHOR.TOP, line_spacing: float = 1.18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.03)
    tf.margin_top = tf.margin_bottom = Inches(0.02)
    for i, para_txt in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        r = p.add_run()
        r.text = para_txt
        r.font.name = FONT_NAME
        r.font.size = Pt(size)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
    return tb


def add_notes(slide, text: str) -> None:
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_header(slide, kicker: str, title: str, active_step: int, slide_num: int, total: int = 17) -> None:
    set_bg(slide, BG_PAPER)
    add_text(slide, 0.62, 0.42, 9.2, 0.28, kicker.upper(), size=11, bold=True, color=BLUE)
    add_text(slide, 0.62, 0.72, 12.05, 0.68, title, size=25.5, bold=True, color=INK, line_spacing=1.08)
    for idx in range(1, 5):
        px = 10.42 + (idx - 1) * 0.58
        add_rect(slide, px, 0.42, 0.48, 0.29, BLUE if idx == active_step else PILL_IDLE, rounded=True, radius=0.45)
        add_text(slide, px, 0.42, 0.48, 0.29, f"0{idx}", size=9.5, bold=True,
                 color=WHITE if idx == active_step else MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(slide, 0.62, 6.88, 12.10, 0.014, CARD_LINE)
    add_text(slide, 0.62, 6.94, 7.0, 0.30, "Film Nabzı · Sude Demiroğlu (243303024) · Atatürk Üniversitesi", size=9, color=MUTED)
    add_text(slide, 11.75, 6.94, 0.97, 0.30, f"{slide_num} / {total}", size=9.5, bold=True, color=MUTED, align=PP_ALIGN.RIGHT)


def style_table(tbl, col_widths: list[float], rows: list[list[str]], font_pt: float = 10.0,
                right_cols: set[int] | None = None, highlight_row: Optional[int] = None):
    right_cols = right_cols or set()
    for ci, cw in enumerate(col_widths):
        tbl.columns[ci].width = Inches(cw)
    for ri, rvals in enumerate(rows):
        for ci, val in enumerate(rvals):
            cell = tbl.cell(ri, ci)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.margin_left = Inches(0.07)
            cell.margin_right = Inches(0.07)
            cell.margin_top = Inches(0.035)
            cell.margin_bottom = Inches(0.035)
            cell.fill.solid()
            if ri == 0:
                cell.fill.fore_color.rgb = NAVY
            elif highlight_row is not None and ri == highlight_row:
                cell.fill.fore_color.rgb = LIGHT_BLUE
            elif ri % 2 == 0:
                cell.fill.fore_color.rgb = RGBColor(0xEE, 0xF1, 0xF5)
            else:
                cell.fill.fore_color.rgb = WHITE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            p.alignment = PP_ALIGN.RIGHT if ci in right_cols else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_NAME
            r.font.size = Pt(font_pt - 0.5 if ri == 0 else font_pt)
            r.font.bold = (ri == 0 or ri == highlight_row)
            r.font.color.rgb = WHITE if ri == 0 else INK


# ====================== BESPOKE SLIDE CHARTS ======================
def _base_rc() -> None:
    plt.rcParams.update({
        "font.family": "Liberation Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "grid.color": "#CBD5E1",
        "grid.alpha": 0.45,
        "grid.linestyle": "--",
    })


def chart_sources_bar(out: Path) -> None:
    _base_rc()
    names = ["IMDB (EN)", "Rotten T. (EN)", "TFLai (TR)", "BP300 (TR)", "HUMIR Film (TR)"]
    neg = [25000, 5331, 13964, 203, 21312]
    pos = [25000, 5331, 43336, 3281, 20836]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.6, 2.55), dpi=220)
    fig.patch.set_facecolor(HEX_BG); ax.set_facecolor(HEX_BG)
    ax.barh(y, neg, color=HEX_CRIMSON, label="Olumsuz (0)", height=0.58)
    ax.barh(y, pos, left=neg, color=HEX_TEAL, label="Olumlu (1)", height=0.58)
    for i, (n, p) in enumerate(zip(neg, pos)):
        ax.text(n + p + 900, i, f"{n+p:,}".replace(",", "."), va="center", fontsize=8, fontweight="bold", color=HEX_INK)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5, color=HEX_INK)
    ax.invert_yaxis(); ax.set_xlim(0, 69000)
    ax.set_title("İkili Etiketli Kaynak Dağılımı (HUMIR: Colab Filtreli)", fontsize=8.9, fontweight="bold", color=HEX_INK, pad=22)
    ax.legend(ncol=2, frameon=False, fontsize=7.8, loc="lower center", bbox_to_anchor=(0.48, 1.00))
    ax.grid(axis="x"); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(out, dpi=220, facecolor=HEX_BG); plt.close(fig)


def chart_quality_bars(out: Path) -> None:
    _base_rc()
    labels = ["IMDB <br /> HTML\n(yorum)", "TFLai+BP300\nbelirsiz (2,5–3,9)", "TFLai–HUMIR\ntekrar", "HUMIR otel\nkelimeli (Colab)", "TFLai–BP300\ntekrar", "IMDB eğ.–test\nçakışma"]
    vals = [29200, 26823, 10333, 9889, 1210, 123]
    cols = [HEX_NAVY, HEX_BLUE, HEX_AMBER, HEX_CRIMSON, HEX_AMBER, HEX_TEAL]
    fig, ax = plt.subplots(figsize=(11.4, 2.15), dpi=220)
    fig.patch.set_facecolor(HEX_BG); ax.set_facecolor(HEX_BG)
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.55, color=cols)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 750, f"{v:,}".replace(",", "."), ha="center", fontsize=8.5, fontweight="bold", color=HEX_INK)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.2, color=HEX_INK)
    ax.set_ylim(0, 35500); ax.set_ylabel("Satır sayısı", fontsize=8.5)
    ax.grid(axis="y"); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(out, dpi=220, facecolor=HEX_BG); plt.close(fig)


def chart_len_compare(out: Path) -> None:
    _base_rc()
    cats = ["IMDB\n(Uzun EN)", "Beyazperde\n(Gerçek TR)", "Rotten T.\n(Kısa EN)"]
    means = [230.0, 41.1, 19.1]
    meds = [174.0, 25.0, 18.5]
    x = np.arange(len(cats)); w = 0.34
    fig, ax = plt.subplots(figsize=(5.5, 3.45), dpi=220)
    fig.patch.set_facecolor(HEX_BG); ax.set_facecolor(HEX_BG)
    b1 = ax.bar(x - w / 2, means, w, color=HEX_NAVY, label="Ortalama token")
    b2 = ax.bar(x + w / 2, meds, w, color=HEX_BLUE, label="Medyan token")
    for bars in (b1, b2):
        for b in bars:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 5, f"{v:.1f}".replace(".", ","), ha="center", fontsize=8.5, fontweight="bold")
    ax.axhline(200, color=HEX_CRIMSON, ls="--", lw=1.4, label="max_len = 200")
    ax.set_xticks(x); ax.set_xticklabels(cats, fontsize=9, color=HEX_INK)
    ax.set_ylim(0, 275); ax.set_ylabel("Token sayısı", fontsize=9)
    ax.set_title("Test Kümelerinde Yorum Uzunluğu Farkı (Colab)", fontsize=9.8, fontweight="bold", color=HEX_INK)
    ax.grid(axis="y"); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8.2)
    plt.tight_layout(); plt.savefig(out, dpi=220, facecolor=HEX_BG); plt.close(fig)


def chart_bucket_lstm_xlmr(lb: dict, out: Path) -> None:
    _base_rc()
    cats = [
        ("IMDB ≤100", lb["en_imdb"]["kisa_<=100"]),
        ("IMDB 101–300", lb["en_imdb"]["orta_101_300"]),
        ("IMDB >300", lb["en_imdb"]["uzun_>300"]),
        ("RT Kısa", lb["en_rt_short"]),
        ("TR ≤20", lb["tr_beyazperde"]["kisa_<=20"]),
        ("TR 21–60", lb["tr_beyazperde"]["orta_21_60"]),
        ("TR >60", lb["tr_beyazperde"]["uzun_>60"]),
    ]
    labels = [c[0] for c in cats]
    lstm_v = [c[1]["lstm"]["f1"] for c in cats]
    xlmr_v = [c[1]["xlmr"]["f1"] for c in cats]
    x = np.arange(len(labels)); w = 0.36
    fig, ax = plt.subplots(figsize=(6.45, 3.45), dpi=220)
    fig.patch.set_facecolor(HEX_BG); ax.set_facecolor(HEX_BG)
    b1 = ax.bar(x - w / 2, lstm_v, w, color=HEX_TEAL, label="LSTM (D5)")
    b2 = ax.bar(x + w / 2, xlmr_v, w, color=HEX_NAVY, label="XLM-RoBERTa")
    for b in b1:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}".replace(".", ","),
                ha="center", fontsize=6.4, fontweight="bold", color=HEX_TEAL, rotation=90, va="bottom")
    for b in b2:
        v = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, v + 0.005, f"{v:.3f}".replace(".", ","),
                ha="center", fontsize=6.4, fontweight="bold", color=HEX_NAVY, rotation=90, va="bottom")
    ax.axvline(3.5, color="#94A3B8", ls=":", lw=1.3)
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.1, color=HEX_INK)
    ax.set_ylim(0.70, 1.03); ax.set_ylabel("F1-Skoru", fontsize=9)
    ax.set_title("Uzunluk Grubuna Göre LSTM vs XLM-RoBERTa", fontsize=9.8, fontweight="bold", color=HEX_INK)
    ax.grid(axis="y"); ax.set_axisbelow(True)
    ax.legend(ncol=2, frameon=False, fontsize=8.2, loc="upper right")
    plt.tight_layout(); plt.savefig(out, dpi=220, facecolor=HEX_BG); plt.close(fig)


def chart_hard_reviews_lstm(hr: dict, out: Path) -> None:
    _base_rc()
    name_map = [
        ("tr_emoji", "TR Emoji (n=120)", HEX_TEAL),
        ("tr_olumsuzluk", "TR Olumsuzluk (n=56)", HEX_TEAL),
        ("tr_karisik_duygu", "TR Karışık / ama (n=120)", HEX_TEAL),
        ("en_argo", "EN Argo (n=120)", HEX_NAVY),
        ("tr_argo", "TR Argo (n=111)", HEX_AMBER),
        ("en_karisik_duygu", "EN Karışık (n=120)", HEX_NAVY),
        ("en_olumsuzluk", "EN Olumsuzluk (n=120)", HEX_CRIMSON),
    ]
    items = [(lbl, hr[k]["f1"], col) for k, lbl, col in name_map if k in hr]
    y = np.arange(len(items))
    fig, ax = plt.subplots(figsize=(6.0, 3.95), dpi=220)
    fig.patch.set_facecolor(HEX_BG); ax.set_facecolor(HEX_BG)
    ax.barh(y, [it[1] for it in items], color=[it[2] for it in items], height=0.58)
    for i, (_, val, _) in enumerate(items):
        ax.text(val + 0.01, i, f"{val:.3f}".replace(".", ","), va="center", fontsize=8.5, fontweight="bold", color=HEX_INK)
    ax.set_yticks(y); ax.set_yticklabels([it[0] for it in items], fontsize=8.6, color=HEX_INK)
    ax.invert_yaxis(); ax.set_xlim(0.50, 1.02)
    ax.set_xlabel("LSTM (D5) F1-Skoru", fontsize=8.8)
    ax.set_title("Gerçek Zor Yorumlar Testi (Colab Pro GPU)", fontsize=9.8, fontweight="bold", color=HEX_INK)
    ax.grid(axis="x"); ax.set_axisbelow(True)
    plt.tight_layout(); plt.savefig(out, dpi=220, facecolor=HEX_BG); plt.close(fig)


def chart_param_donut(out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.0, 2.5), dpi=220)
    fig.patch.set_facecolor(HEX_BG); ax.set_facecolor(HEX_BG)
    sizes = [3840000, 49408, 65]
    ax.pie(sizes, colors=[HEX_NAVY, HEX_BLUE, HEX_AMBER], startangle=90,
           wedgeprops=dict(width=0.40, edgecolor=HEX_BG, linewidth=2))
    ax.text(0, 0.06, "%98,7", ha="center", va="center", fontsize=15, fontweight="bold", color=HEX_NAVY)
    ax.text(0, -0.22, "Embedding", ha="center", va="center", fontsize=8.5, color=HEX_MUTED)
    ax.set_title("3.889.473 Parametre Dağılımı", fontsize=9.2, fontweight="bold", color=HEX_INK, pad=2)
    plt.tight_layout(); plt.savefig(out, dpi=220, facecolor=HEX_BG); plt.close(fig)


def draw_chip_row(slide, x: float, y: float, chips: list[str], bg: RGBColor, fg: RGBColor,
                  border: RGBColor, max_w: float = 11.4, fs: float = 11.5) -> None:
    cx, cy = x, y
    for tok in chips:
        cw = max(0.56, len(tok) * 0.115 + 0.24)
        if cx + cw > x + max_w:
            cx = x
            cy += 0.50
        add_rect(slide, cx, cy, cw, 0.39, bg, border, rounded=True, radius=0.22, line_pt=0.75)
        add_text(slide, cx, cy, cw, 0.39, tok, size=fs, bold=True, color=fg,
                 align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
        cx += cw + 0.09


def draw_phone_card(slide, x: float, y: float, w: float, h: float, title: str, accent: RGBColor,
                    badge: str, lines: list[str]) -> None:
    add_rect(slide, x, y, w, h, RGBColor(0x1E, 0x29, 0x3B), rounded=True, radius=0.10)
    add_rect(slide, x + 0.09, y + 0.20, w - 0.18, h - 0.34, WHITE, rounded=True, radius=0.05)
    add_rect(slide, x + w * 0.35, y + 0.08, w * 0.30, 0.05, RGBColor(0x47, 0x55, 0x69), rounded=True, radius=0.5)
    add_rect(slide, x + 0.09, y + 0.20, w - 0.18, 0.42, accent)
    add_text(slide, x + 0.14, y + 0.20, w - 0.28, 0.42, title, size=9.2, bold=True,
             color=WHITE, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(slide, x + 0.18, y + 0.74, w - 0.36, 0.30, LIGHT_BLUE, BLUE, rounded=True, radius=0.35, line_pt=0.6)
    add_text(slide, x + 0.18, y + 0.74, w - 0.36, 0.30, badge, size=7.6, bold=True, color=NAVY,
             align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_text(slide, x + 0.18, y + 1.15, w - 0.36, h - 1.46, "\n".join(lines), size=7.8,
             color=INK, line_spacing=1.34)


def main() -> None:
    cb: Dict[str, Any] = load_json("colab_results.json")
    parity: list[dict[str, Any]] = load_json("parity_test_25.json") or []
    if not cb:
        raise RuntimeError("data/processed/colab_results.json missing!")

    ab_map = {r["name"]: r for r in cb["expansion_ablation"]}
    d1, d2, d3, d4, d5, dctrl = (
        ab_map["D1_Yalnizca_IMDB"],
        ab_map["D2_IMDB_plus_RT"],
        ab_map["D3_EN_plus_OPUS_Ceviri"],
        ab_map["D4_EN_plus_Gercek_TR"],
        ab_map["D5_Hepsi_LSTM"],
        ab_map["D_KONTROL_AyniBoyut"],
    )
    tf = cb["tfidf_lr"]
    bilstm = cb["bilstm"]
    gru = cb["gru"]
    cnn1d = cb["cnn1d"]
    pulse = cb["lstm_pulse_trained"]
    xlmr = cb["transformer_xlmr"]
    oov = cb["oov_pct"]
    len_a = cb["length_exp_A"]
    len_b = cb["length_exp_B"]
    len_c = cb["length_exp_C"]
    ed = cb["early_decision"]
    tr_curve = cb["turkish_learning_curve"]
    typo = cb["typo_robustness_lstm"]
    amb = cb["ambiguous_3star_tr"]
    mt_ir = cb["multitask_irony_exp"]
    hr = cb["hard_reviews_lstm"]
    tfl_dyn = cb["tflite_comparison"]["dynamic"]
    tfl_fp32 = cb["tflite_comparison"]["fp32"]
    max_par_diff = max(abs(r["keras_prob"] - r["tflite_prob"]) for r in parity) if parity else 0.0

    # Build fresh slide charts from Colab GPU data
    p_src = SL_FIG / "sources_bar.png"
    p_qual = SL_FIG / "quality_bars.png"
    p_len_c = SL_FIG / "len_compare.png"
    p_bkt = SL_FIG / "bucket_lstm_xlmr.png"
    p_hard = SL_FIG / "hard_reviews_lstm.png"
    p_donut = SL_FIG / "param_donut.png"

    chart_sources_bar(p_src)
    chart_quality_bars(p_qual)
    chart_len_compare(p_len_c)
    chart_bucket_lstm_xlmr(len_b, p_bkt)
    chart_hard_reviews_lstm(hr, p_hard)
    chart_param_donut(p_donut)

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ==================== SLIDE 1: DARK COVER ====================
    sl = prs.slides.add_slide(blank)
    set_bg(sl, BG_DARK)
    logo = FIG / "film_nabzi_logo.png"
    if logo.exists():
        sl.shapes.add_picture(str(logo), Inches(0.75), Inches(0.70), width=Inches(1.20))
    add_rect(sl, 0.75, 2.38, 1.15, 0.06, BLUE)
    add_text(sl, 0.75, 2.58, 11.2, 1.15, "Film Nabzı", size=50, bold=True, color=WHITE)
    add_text(sl, 0.75, 3.72, 10.6, 0.90,
             "İki dilli film yorumlarında duygu analizi,\nmetin uzunluğunun etkisi ve kelime bazlı Duygu Nabzı",
             size=21, color=LIGHT_TXT, line_spacing=1.32)
    add_text(sl, 0.75, 5.45, 11.0, 0.40, "Hazırlayan: Sude Demiroğlu  ·  Öğrenci No: 243303024", size=15, bold=True, color=WHITE)
    add_text(sl, 0.75, 5.90, 11.0, 0.36, "Atatürk Üniversitesi · Uygulamalı Bilimler Fakültesi · Veri Bilimi ve Analitiği – 3. Sınıf", size=13, color=LIGHT_TXT)
    add_text(sl, 0.75, 6.28, 11.0, 0.36, "Öğretim Üyesi: Mahmut Ensar GÖKTAŞ  ·  Teslim: 23.12.2026", size=13, color=LIGHT_TXT)
    add_notes(sl, "Merhaba hocam. Derin Öğrenme dersi Proje 5 kapsamında hazırladığım Film Nabzı projesini sunacağım. IMDB başlangıç veri setini İngilizce ve Türkçe gerçek film yorumlarıyla genişlettim, tüm deneyleri Google Colab Pro GPU üzerinde çalıştırdım ve tek yönlü LSTM modelini internetsiz çalışan bir Android uygulamasına yerleştirdim.")

    # ==================== SLIDE 2: PROBLEM VE HEDEF ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Problem ve hedef", "IMDB ile eğitilen bir model Türkçe ve kısa yorumları anlayabilir mi?", 1, 2)
    add_text(sl, 0.62, 1.60, 12.1, 0.74,
             "Konu: IMDB + Embedding + LSTM ile duygu analizi ve metin uzunluğunun etkisi. IMDB yalnızca İngilizce ve uzun yorumlardan oluşuyor; bu çalışmada kısa İngilizce, Türkçe ve YouTube tarzı yorumları aynı sisteme dâhil ettim.",
             size=14.5, color=MUTED, line_spacing=1.30)
    for i, (num, hdr, desc) in enumerate([
        ("1", "Genişletme", "İkinci İngilizce (Rotten Tomatoes) ve üç gerçek Türkçe kaynak eklemek başarıyı nasıl değiştirir? Miktar mı, çeşitlilik mi?"),
        ("2", "Mimari kıyası", "LSTM, BiLSTM, GRU, 1D-CNN, TF-IDF+LR ve XLM-RoBERTa-base aynı sabit test kümelerinde nasıl sıralanır?"),
        ("3", "Metin uzunluğu", "Yorumun uzunluğu, max_len sınırı (3 tohum) ve kesme yönü (post/pre) başarıyı nasıl etkiler?"),
        ("4", "Nabız & mobil", "Kelime bazlı Duygu Nabzı ve Erken Karar ne gösterir? Model telefonda internetsiz çalışabilir mi?"),
    ]):
        cx = 0.62 + i * 3.09
        add_rect(sl, cx, 2.75, 2.86, 3.12, CARD, CARD_LINE, rounded=True)
        add_text(sl, cx + 0.24, 3.05, 0.80, 0.65, num, size=36, bold=True, color=BLUE)
        add_text(sl, cx + 0.24, 3.82, 2.40, 0.42, hdr, size=17.5, bold=True, color=INK)
        add_text(sl, cx + 0.24, 4.32, 2.38, 1.32, desc, size=13, color=MUTED, line_spacing=1.32)
    add_text(sl, 0.62, 6.22, 12.1, 0.36,
             "Not: Bu sunumdaki tüm deneysel metrik ve grafikler Google Colab Pro GPU (TF 2.22.0, SEED=42, 23.12.2026) çalıştırmasından alındı.",
             size=11, italic=True, color=TEAL)
    add_notes(sl, "Çalışmayı dört net soru üzerine kurdum: veri genişletme, mimari kıyası, metin uzunluğu ve Duygu Nabzı ile çevrimdışı mobil uygulama. Sunumdaki her sayı ve grafik Google Colab Pro GPU üzerinde bizzat çalıştırdığım sonuçlardan geliyor; olumsuz sonuçları da açıkça paylaşıyorum.")

    # ==================== SLIDE 3: VERİ SETİ ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Veri seti", "İki İngilizce, üç Türkçe film kaynağı ve iki ironi seti", 1, 3)
    tsh = sl.shapes.add_table(8, 4, Inches(0.62), Inches(1.68), Inches(6.90), Inches(3.85))
    style_table(tsh.table, [3.05, 1.65, 0.72, 1.48], [
        ["Kaynak (Lisans)", "Rol", "Dil", "Ham boyut"],
        ["IMDB — Maas vd., 2011", "Başlangıç (uzun)", "EN", "50.000"],
        ["Rotten Tomatoes — 2005", "Genişletme 1 (kısa)", "EN", "10.662"],
        ["TFLai Beyazperde (CC0)", "Genişletme 2 (TR)", "TR", "83.227"],
        ["Beyazperde Top-300", "Genişletme 3 (TR)", "TR", "4.380"],
        ["winvoker / HUMIR", "Genişletme 4 (filtreli)", "TR", "65.000"],
        ["IronyTR + SemEval-2018", "İroni testi", "TR/EN", "600 + 3.646"],
        ["opus-mt-tc-big-en-tr", "Yalnız eğitim çeviri", "EN→TR", "6.000"],
    ], font_pt=10, right_cols={3})
    sl.shapes.add_picture(str(p_src), Inches(7.72), Inches(1.66), width=Inches(5.00))

    for i, (big, sub, col) in enumerate([
        ("21.061 → 79.506", "eğitim yorumu (3,77× · 6k çeviri + 6.518 art.)", NAVY),
        ("30.863", "kilitli test (IMDB 24.797 + RT 1.066 + TR 5.000)", TEAL),
        ("37.400 TR", "dengeli gerçek Türkçe eğitim yorumu", BLUE),
    ]):
        kx = 0.62 + i * 4.12
        add_rect(sl, kx, 5.72, 3.86, 0.94, CARD, CARD_LINE, rounded=True)
        add_text(sl, kx + 0.22, 5.80, 3.42, 0.44, big, size=21, bold=True, color=col)
        add_text(sl, kx + 0.22, 6.26, 3.42, 0.30, sub, size=10.1, color=MUTED)
    add_notes(sl, "Başlangıç veri setimiz 50.000 yorumluk IMDB. Kısa İngilizce için Rotten Tomatoes, Türkçe için TFLai, BP300 ve otel yorumları temizlenmiş HUMIR, ironi için IronyTR ve SemEval-2018 ekledim. İlk denediğim opus-mt-en-tr HTTP 401 verdiği için açık lisanslı opus-mt-tc-big-en-tr modeline geçtim ve 6.000 IMDB eğitim yorumunu 118,4 saniyede Türkçeye çevirdim.")

    # ==================== SLIDE 4: VERİ TEMİZLİĞİ ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Veri temizliği", "Genişletirken otel kirliliğini ve eğitim–test sızıntısını önledim", 1, 4)
    for i, (big, sub, col, body) in enumerate([
        ("9.889", "HUMIR otel satırı atıldı", CRIMSON,
         "Makalede film + otel yorumları karışık geçiyordu. Colab denetiminde otel kelimeli 9.889 satırı sildim; 42.148 film satırını tuttum."),
        ("10.333", "TFLai–HUMIR tekrarı", AMBER,
         "Türkçe kaynaklar aynı siteden geldiği için 10.333 tekrar buldum; TFLai–BP300'de 1.210, BP300–HUMIR'de 673 tekrar temizlendi."),
        ("0", "Sızıntı (tüm kontroller)", TEAL,
         "IMDB'deki 123 eğitim–test çakışması silindi; RT–IMDB çakışması 0. Tüm bölümler çeviri ve artırmadan önce kilitlendi."),
    ]):
        cx = 0.62 + i * 4.10
        add_rect(sl, cx, 1.72, 3.86, 2.52, CARD, CARD_LINE, rounded=True)
        add_rect(sl, cx, 1.72, 3.86, 0.08, col)
        add_text(sl, cx + 0.26, 1.94, 3.34, 0.66, big, size=38, bold=True, color=col)
        add_text(sl, cx + 0.26, 2.64, 3.34, 0.36, sub, size=15, bold=True, color=INK)
        add_text(sl, cx + 0.26, 3.04, 3.34, 1.06, body, size=11.5, color=MUTED, line_spacing=1.28)
    sl.shapes.add_picture(str(p_qual), Inches(0.85), Inches(4.46), width=Inches(11.6))
    add_notes(sl, "En özenli bölüm veri kalitesi denetimiydi. HUMIR içinde otel yorumlarının karıştığını yakaladım ve 9.889 satırı çıkardım. 29.200 IMDB yorumunda <br /> HTML etiketi, 26.823 belirsiz 2,5–3,9 yıldızlı yorum ve 123 eğitim–test çakışması temizlendi. OPUS-MT örneklerini kontrol ettiğimde 'good plot' -> 'iyi bir arsanın' gibi hatalar gördüğüm için çeviriyi gerçek Türkçe teste hiç sokmadım.")

    # ==================== SLIDE 5: ÖN İŞLEME ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Ön işleme", "Türkçeye ve mobil uygulamaya özgü üç özel adım", 1, 5)
    cols_5 = [
        ("1 · I / İ ve U+0307", NAVY,
         "Python .lower() Türkçeyi bilmez:\n\n\"IŞIK\" → \"işik\"  (hatalı)\n\"İYİ\" → \"i̇yi̇\"  (gizli U+0307)\n\nÖnce I→ı, İ→i çevirip U+0307 sildim; EN modunda IMDB korundu."),
        ("2 · Küçük harf emoji", TEAL,
         "Emojileri silmedim, korudum:\n\n\"Harika film 🤮\"\n→ harika film emoji_vomit\n\nKüçültmeden sonra küçük harfli ASCII kullanarak I→ı bölünmesini önledim."),
        ("3 · Dil tespiti", BLUE,
         "Kullanıcı dil seçmeden yazıyor.\n\nTürkçe harfler + sık kelime sayımıyla tr / en / mixed tespiti:\nEN %99,8 · TR %99,0 doğruluk.\n(500'er gerçek test yorumu)"),
    ]
    for i, (hdr, col, body) in enumerate(cols_5):
        cx = 0.62 + i * 4.10
        add_rect(sl, cx, 1.82, 3.86, 3.15, CARD, CARD_LINE, rounded=True)
        add_rect(sl, cx, 1.82, 3.86, 0.08, col)
        add_text(sl, cx + 0.26, 2.08, 3.34, 0.42, hdr, size=17, bold=True, color=col)
        add_text(sl, cx + 0.26, 2.60, 3.34, 2.15, body, size=13, color=INK, line_spacing=1.32)

    add_rect(sl, 0.62, 5.28, 12.10, 1.24, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.90, 5.44, 3.6, 0.32, "Gerçek boru hattı örneği:", size=12, bold=True, color=NAVY)
    add_text(sl, 0.90, 5.82, 4.9, 0.46, "\"IŞIK harika <br /> 👍\"", size=16, bold=True, color=MUTED)
    add_text(sl, 5.80, 5.80, 0.55, 0.46, "→", size=22, bold=True, color=BLUE, align=PP_ALIGN.CENTER)
    draw_chip_row(sl, 6.45, 5.82, ["ışık", "harika", "emoji_thumbs_up"], LIGHT_TEAL, TEAL, TEAL, max_w=6.0, fs=12.5)
    add_notes(sl, "Uygulamada Python olmadığı için ön işleme adımlarını Dart'ta birebir yeniden yazdım. Dil tespitçim 500 İngilizce yorumda yüzde 99,8, 500 Türkçe yorumda yüzde 99,0 doğruluk verdi. Kalan çok az hata yabancı oyuncu ve film adı ağırlıklı yorumlardan kaynaklandı.")

    # ==================== SLIDE 6: TOKENİZER (REAL OOV!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Tokenizer", "Kelime sözlüğünde TR %14,89 OOV, WordPiece’te %0,0 [UNK]", 1, 6)
    add_text(sl, 0.62, 1.62, 11.8, 0.46, "“sıkıcılıktan uyuyakaldım , senaryo yetersiz”  —  eklemeli dil etkisi:", size=16, italic=True, color=INK)

    add_rect(sl, 0.62, 2.24, 12.10, 1.50, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.88, 2.40, 10.5, 0.34, f"Kelime sözlüğü (vocab.json · 30.000) — IMDB %{fmt(oov['imdb_en'],2)} · RT %{fmt(oov['rt_en'],2)} · TR %{fmt(oov['tr'],2)} OOV", size=13, bold=True, color=CRIMSON)
    draw_chip_row(sl, 0.88, 2.90, ["<oov>", "<oov>", ",", "senaryo", "yetersiz"], LIGHT_RED, CRIMSON, CRIMSON, max_w=11.4, fs=13)

    add_rect(sl, 0.62, 3.98, 12.10, 1.50, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.88, 4.14, 10.5, 0.34, f"WordPiece alt-kelime (16.000) — TR test [UNK] oranı: %{fmt(oov['wordpiece_16k_tr_unk'],1)}!", size=13, bold=True, color=TEAL)
    draw_chip_row(sl, 0.88, 4.64, ["sıkı", "##cılık", "##tan", "uyuya", "##kal", "##dım", ",", "senaryo", "yetersiz"], LIGHT_TEAL, TEAL, TEAL, max_w=11.4, fs=12.5)

    for i, (t1, t2) in enumerate([
        ("TR OOV: %14,89", "Eklemeli yapı nedeniyle Türkçe kelimelerin neredeyse 7'de 1'i sözlük dışında kalıyor."),
        ("WordPiece: %0,0", "16.000 alt-kelime parçası kök ve ekleri böldüğü için bilinmeyen belirteç üretmiyor."),
        ("Mobil tercih", "Dart paritesi sıfır riskli olduğu için ana TFLite'ta 30k vocab kullandım; WordPiece gelecek adım."),
    ]):
        kx = 0.62 + i * 4.12
        add_rect(sl, kx, 5.74, 3.86, 0.90, CARD, CARD_LINE, rounded=True)
        add_text(sl, kx + 0.22, 5.83, 3.42, 0.34, t1, size=13.5, bold=True, color=NAVY)
        add_text(sl, kx + 0.22, 6.17, 3.42, 0.40, t2, size=10.3, color=MUTED)
    add_notes(sl, "Bu projenin en çarpıcı dilbilimsel bulgularından biri: 30.000 kelimelik sözlük İngilizce IMDB'de sadece yüzde 3,58 OOV üretirken Türkçede yüzde 14,89 OOV verdi. Aynı veride eğittiğim 16.000 parçalık WordPiece bunu yüzde 0,0'a indirdi. Mobil uygulamada Dart paritesini risksiz ve hızlı tutmak için kelime sözlüğünü korudum ama WordPiece entegrasyonunu en güçlü sonraki adım olarak raporladım.")

    # ==================== SLIDE 7: MODEL MİMARİSİ ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Model mimarisi", "Tek yönlü Embedding + LSTM: 3,89 milyon parametre, sıfırdan", 2, 7)
    blocks = [("Giriş", "200 token id\npost-pad"), ("Embedding", "30.000 × 128\nmask_zero=True"), ("SpatialDropout", "0,2\n(cuDNN dostu)"), ("LSTM (64)", "49.408 param.\ntek yönlü"), ("Dropout + Dense", "0,3 → 1\nsigmoid")]
    for i, (b1, b2) in enumerate(blocks):
        bx = 0.62 + i * 2.46
        add_rect(sl, bx, 1.78, 2.22, 1.18, NAVY if i == 3 else CARD, NAVY if i == 3 else CARD_LINE, rounded=True)
        add_text(sl, bx + 0.08, 1.94, 2.06, 0.36, b1, size=13.5, bold=True, color=WHITE if i == 3 else NAVY, align=PP_ALIGN.CENTER)
        add_text(sl, bx + 0.08, 2.34, 2.06, 0.50, b2, size=11, color=LIGHT_TXT if i == 3 else MUTED, align=PP_ALIGN.CENTER)
        if i < len(blocks) - 1:
            add_text(sl, bx + 2.22, 2.12, 0.24, 0.45, "→", size=20, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

    add_rect(sl, 0.62, 3.30, 4.18, 3.12, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.88, 3.50, 3.66, 0.38, "Eğitim ayarları (Colab GPU)", size=15.5, bold=True, color=NAVY)
    add_text(sl, 0.88, 3.96, 3.66, 2.30,
             "• Kayıp: Binary cross-entropy\n"
             "• Optimizasyon: Adam, lr = 0,001\n"
             "• Gradient clipping: clipnorm = 1,0\n"
             "• Batch size 128 · maks 8 epoch\n"
             "• EarlyStopping (patience = 2)\n"
             "• Tohum: 42 (uzunlukta 3 tohum)\n"
             "• GPU hızı: RNN içinde dropout = 0",
             size=12.2, color=INK, line_spacing=1.34)

    add_rect(sl, 5.05, 3.30, 3.90, 3.12, CARD, CARD_LINE, rounded=True)
    add_text(sl, 5.31, 3.50, 3.38, 0.38, "Karşılaştırılan modeller", size=15.5, bold=True, color=NAVY)
    add_text(sl, 5.31, 3.96, 3.38, 2.30,
             "• TF-IDF (40k) + Lojistik Reg.\n"
             "• LSTM(64) — 3.889.473 param.\n"
             "• Nabız LSTM (%25 rastgele kesme)\n"
             "• BiLSTM(64) — 3.938.945 param.\n"
             "• GRU(64) — 3.877.313 param.\n"
             "• 1D-CNN(96×5) — 3.901.633 param.\n"
             "• XLM-RoBERTa-base (278M, fp16)",
             size=12.2, color=INK, line_spacing=1.34)

    add_rect(sl, 9.20, 3.30, 3.52, 3.12, CARD, CARD_LINE, rounded=True)
    sl.shapes.add_picture(str(p_donut), Inches(9.35), Inches(3.55), width=Inches(3.22))
    add_text(sl, 9.35, 5.75, 3.22, 0.56, "Duygu Nabzı için tek yönlü LSTM\nseçildi: nedensel okuma sağlar.", size=10.8, color=MUTED, align=PP_ALIGN.CENTER)
    add_notes(sl, "Ana modelimizde toplam 3.889.473 parametre var; yüzde 98,7'si embedding katmanında. GPU'da cuDNN çekirdeğinin hızlı çalışması için SpatialDropout1D(0,2) ve RNN sonrası Dropout(0,3) kullanıp LSTM içinde dropout=0 bıraktım.")

    # ==================== SLIDE 8: ANA BULGU (REAL GPU HERO!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Ana bulgu · gerçek GPU LSTM", "Aynı model, aynı ayarlar, aynı test kümesi: Türkçe F1", 2, 8)
    add_rect(sl, 0.62, 1.98, 5.75, 3.40, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.90, 2.28, 5.20, 1.40, fmt(d1["tr_test"]["f1"]), size=78, bold=True, color=MUTED, align=PP_ALIGN.CENTER)
    add_text(sl, 0.90, 3.90, 5.20, 0.85, f"D1: Sadece IMDB (EN) · n = 21.061\n(Doğruluk: %{fmt(d1['tr_test']['accuracy']*100,1)})", size=16.5, color=MUTED, align=PP_ALIGN.CENTER, line_spacing=1.32)

    add_text(sl, 6.37, 3.05, 0.60, 0.80, "→", size=42, bold=True, color=BLUE, align=PP_ALIGN.CENTER)

    add_rect(sl, 6.96, 1.98, 5.75, 3.40, LIGHT_TEAL, TEAL, rounded=True, line_pt=1.8)
    add_text(sl, 7.24, 2.28, 5.20, 1.40, fmt(d4["tr_test"]["f1"]), size=78, bold=True, color=TEAL, align=PP_ALIGN.CENTER)
    add_text(sl, 7.24, 3.90, 5.20, 0.85, f"D4: 2 EN + 3 gerçek TR · n = 66.988\n(+46,0 puan F1 · Doğruluk: %{fmt(d4['tr_test']['accuracy']*100,1)})", size=16.5, bold=True, color=NAVY, align=PP_ALIGN.CENTER, line_spacing=1.32)

    add_rect(sl, 0.62, 5.66, 12.10, 0.92, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.90, 5.78, 11.55, 0.68,
             f"D_KONTROL (n = 21.061, D1 ile BİREBİR aynı boyut): TR F1 = {fmt(dctrl['tr_test']['f1'])} (+43,7 puan) → kazanç miktardan değil dil çeşitliliğinden!\n"
             f"İngilizceye zarar vermedi: IMDB F1 {fmt(d1['en_test']['f1'])} → {fmt(d4['en_test']['f1'])}  ·  RT Kısa EN F1 {fmt(d1['en_rt_test']['f1'])} → {fmt(d4['en_rt_test']['f1'])} (+5,6 puan).",
             size=12.6, color=INK, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.28)
    add_notes(sl, "En önemli sonucum bu slaytta. Aynı tek yönlü LSTM sadece İngilizce IMDB ile eğitildiğinde Türkçede 0,423 F1'de kaldı. Gerçek Türkçe yorumlar eklendiğinde 0,883'e sıçradı (+46,0 puan). D_KONTROL ile satır sayısını D1 ile birebir aynı (21.061) tuttuğumda bile TR F1 0,860 çıktı; yani artışın nedeni veri miktarı değil dil çeşitliliği.")

    # ==================== SLIDE 9: VERİ GENİŞLETMENİN ETKİSİ (REAL GPU PNG) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Veri genişletmenin etkisi", "Çeviri +33,3 puan, gerçek Türkçe +46,0 puan F1 sıçraması", 2, 9)
    sl.shapes.add_picture(str(FIG / "genisletme_etkisi.png"), Inches(0.55), Inches(1.88), width=Inches(7.38))
    tsh = sl.shapes.add_table(7, 4, Inches(8.10), Inches(1.78), Inches(4.62), Inches(2.92))
    style_table(tsh.table, [1.92, 0.90, 0.90, 0.90], [
        ["Deney (LSTM)", "IMDB", "RT", "TR"],
        ["D1 Yalnız IMDB", fmt(d1["en_test"]["f1"]), fmt(d1["en_rt_test"]["f1"]), fmt(d1["tr_test"]["f1"])],
        ["D2 +Rotten T.", fmt(d2["en_test"]["f1"]), fmt(d2["en_rt_test"]["f1"]), fmt(d2["tr_test"]["f1"])],
        ["D3 +OPUS-MT", fmt(d3["en_test"]["f1"]), fmt(d3["en_rt_test"]["f1"]), fmt(d3["tr_test"]["f1"])],
        ["D4 +Gerçek TR", fmt(d4["en_test"]["f1"]), fmt(d4["en_rt_test"]["f1"]), fmt(d4["tr_test"]["f1"])],
        ["D5 Hepsi+Art.", fmt(d5["en_test"]["f1"]), fmt(d5["en_rt_test"]["f1"]), fmt(d5["tr_test"]["f1"])],
        ["D_KONTROL", fmt(dctrl["en_test"]["f1"]), fmt(dctrl["en_rt_test"]["f1"]), fmt(dctrl["tr_test"]["f1"])],
    ], font_pt=9.6, right_cols={1, 2, 3}, highlight_row=4)

    add_rect(sl, 8.10, 4.86, 4.62, 0.80, CARD, CARD_LINE, rounded=True)
    add_text(sl, 8.30, 4.92, 4.22, 0.68, "OPUS-MT kalite kontrolü: \"good plot\" → \"iyi bir arsanın\", \"bettie page\" → \"bettie sayfası\" gibi hatalar nedeniyle çeviri teste alınmadı.", size=9.8, color=INK, anchor=MSO_ANCHOR.MIDDLE)

    add_rect(sl, 8.10, 5.78, 4.62, 0.80, LIGHT_BLUE, BLUE, rounded=True, line_pt=0.8)
    add_text(sl, 8.30, 5.84, 4.22, 0.68, "D5 (artırmalı) temiz TR'de −0,7 puan ödünleşim verdi (0,883 → 0,876); asıl katkısı yazım hatası ve ASCII direncinde.", size=9.8, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    add_notes(sl, "Solda Google Colab Pro GPU çıktımız olan gerçek grafik yer alıyor. D2'de kısa İngilizce eklemek RT'yi +4,0 puan yükseltti ama Türkçeyi 0,381'e çekti. D3'te OPUS-MT çevirisi tek başına +33,3 puan getirdi. D4 en yüksek temiz LSTM skorunu verdi; D_KONTROL ise aynı 21.061 satırda 0,860 TR F1 ile çeşitliliğin gücünü kanıtladı.")

    # ==================== SLIDE 10: MODEL KARŞILAŞTIRMASI (ALL REAL GPU!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Model karşılaştırması", "XLM-R en yüksek F1, 1D-CNN en hızlı, Nabız LSTM mobilde ideal", 2, 10)
    tsh = sl.shapes.add_table(9, 6, Inches(0.62), Inches(1.70), Inches(12.10), Inches(3.46))
    style_table(tsh.table, [3.50, 1.55, 1.45, 1.40, 1.40, 1.40], [
        ["Model (Colab Pro GPU)", "Param. / Öz.", "ms/yorum", "IMDB F1", "RT F1", "TR F1"],
        ["XLM-RoBERTa-base (20k, fp16)", "278.045.186", fmt(xlmr["inference_ms_per_review"], 3), fmt(xlmr["en_test"]["f1"]), fmt(xlmr["en_rt_test"]["f1"]), fmt(xlmr["tr_test"]["f1"])],
        ["TF-IDF (1–2 gram, 40k) + LR", "40.000", fmt(tf["inference_ms_per_review"], 3), fmt(tf["en_test"]["f1"]), fmt(tf["en_rt_test"]["f1"]), fmt(tf["tr_test"]["f1"])],
        ["LSTM(64) [D4: 2 EN + Gerçek TR]", "3.889.473", fmt(d4["inference_ms_per_review"], 3), fmt(d4["en_test"]["f1"]), fmt(d4["en_rt_test"]["f1"]), fmt(d4["tr_test"]["f1"])],
        ["1D-CNN(96×5) [D5 Hepsi]", "3.901.633", fmt(cnn1d["inference_ms_per_review"], 3), fmt(cnn1d["en_test"]["f1"]), fmt(cnn1d["en_rt_test"]["f1"]), fmt(cnn1d["tr_test"]["f1"])],
        ["BiLSTM(64) [D5 Hepsi]", "3.938.945", fmt(bilstm["inference_ms_per_review"], 3), fmt(bilstm["en_test"]["f1"]), fmt(bilstm["en_rt_test"]["f1"]), fmt(bilstm["tr_test"]["f1"])],
        ["GRU(64) [D5 Hepsi]", "3.877.313", fmt(gru["inference_ms_per_review"], 3), fmt(gru["en_test"]["f1"]), fmt(gru["en_rt_test"]["f1"]), fmt(gru["tr_test"]["f1"])],
        ["LSTM(64) [D5 Hepsi]", "3.889.473", fmt(d5["inference_ms_per_review"], 3), fmt(d5["en_test"]["f1"]), fmt(d5["en_rt_test"]["f1"]), fmt(d5["tr_test"]["f1"])],
        ["LSTM(64) [Nabız %25 kesme — APK]", "3.889.473", fmt(pulse["inference_ms_per_review"], 3), fmt(pulse["en_test"]["f1"]), fmt(pulse["en_rt_test"]["f1"]), fmt(pulse["tr_test"]["f1"])],
    ], font_pt=10.1, right_cols={1, 2, 3, 4, 5}, highlight_row=8)
    # Note: tweak column widths summing to 12.10
    for ci, cw in enumerate([3.95, 1.65, 1.55, 1.65, 1.65, 1.65]):
        tsh.table.columns[ci].width = Inches(cw)

    for i, (hdr, col, desc) in enumerate([
        ("XLM-RoBERTa (üst sınır)", NAVY, "Üç testte de 1. oldu ama 357 sn eğitim ve 1,92 ms/yorum ile LSTM'den 23× daha yavaş; telefonda ağır."),
        ("TF-IDF+LR & 1D-CNN", TEAL, "TF-IDF IMDB'de 0,904; 1D-CNN 14,7 sn'de TR 0,882 ile en hızlı sinir ağı. İkisi de nabız üretemez."),
        ("Nabız LSTM (dürüst bedel)", BLUE, "%25 rastgele kesme IMDB'yi −2,8 puan düşürdü (0,848→0,820); TR korundu (0,877) ve canlı nabız kazandı."),
    ]):
        cx = 0.62 + i * 4.10
        add_rect(sl, cx, 5.38, 3.86, 1.18, CARD, CARD_LINE, rounded=True)
        add_text(sl, cx + 0.20, 5.50, 3.46, 0.34, hdr, size=13.2, bold=True, color=col)
        add_text(sl, cx + 0.20, 5.84, 3.46, 0.62, desc, size=10.6, color=MUTED, line_spacing=1.24)
    add_notes(sl, "Aynı kilitli testlerde 8 modeli yan yana koydum. XLM-RoBERTa en yüksek doğrulukta ama LSTM'den 23 kat yavaş. Doğrusal TF-IDF uzun IMDB'de şaşırtıcı biçimde güçlü (0,904). 1D-CNN ise 14,7 saniyede TR 0,882 ile en hızlı sinir ağı. Mobil uygulamada nedensel Duygu Nabzı üretebildiği için Nabız LSTM'i seçtim ve %25 kesmenin IMDB'deki −2,8 puanlık bedelini dürüstçe raporladım.")

    # ==================== SLIDE 11: METİN UZUNLUĞU · 1 (REAL LSTM vs XLM-R!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Metin uzunluğu · 1", "Uzun (>300) IMDB yorumlarında LSTM 10,9 puan düşüyor", 2, 11)
    sl.shapes.add_picture(str(p_len_c), Inches(0.55), Inches(1.72), width=Inches(5.55))
    sl.shapes.add_picture(str(p_bkt), Inches(6.22), Inches(1.72), width=Inches(6.55))

    for i, (hdr, col, desc) in enumerate([
        ("LSTM uzun metin darboğazı", CRIMSON, "IMDB ≤100: 0,887 → >300: 0,777 (−10,9 puan). Tek gizli durum vektörü + 200 kesme uzak ipuçlarını kaybediyor."),
        ("XLM-RoBERTa farkı", NAVY, "Uzun (>300) IMDB'de 0,854 alarak LSTM'e +7,7 puan fark attı; öz-dikkat uzak bağlamı daha iyi bağlıyor."),
        ("Kısa ve orta TR yorumlar", TEAL, "Türkçe 21–60 kelimede zirvede (LSTM 0,891 / XLM-R 0,906). Kısa RT (19 tok) bağlam azlığından daha zor."),
    ]):
        cx = 0.62 + i * 4.10
        add_rect(sl, cx, 5.48, 3.86, 1.12, CARD, CARD_LINE, rounded=True)
        add_text(sl, cx + 0.20, 5.58, 3.46, 0.30, hdr, size=12.4, bold=True, color=col)
        add_text(sl, cx + 0.20, 5.90, 3.46, 0.60, desc, size=10.5, color=INK, line_spacing=1.22)
    add_notes(sl, "İngilizce IMDB yorumlarının ortalaması 230 token iken Türkçe Beyazperde 41,1 ve Rotten Tomatoes 19,1 token. Sağdaki gerçek GPU kıyasında 300 kelimeyi geçen IMDB yorumlarında LSTM'in 0,887'den 0,777'ye düştüğünü, XLM-RoBERTa'nın ise 0,854 ile arayı 7,7 puan açtığını görüyoruz.")

    # ==================== SLIDE 12: METİN UZUNLUĞU · 2 (REAL 3-SEED + POST/PRE!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Metin uzunluğu · 2", "max_len = 200 en iyi iki dilli denge; TR zirve, IMDB +11,2 puan", 2, 12)
    sl.shapes.add_picture(str(FIG / "stage5_length_experiments.png"), Inches(0.50), Inches(1.88), width=Inches(6.62))

    add_rect(sl, 7.26, 1.74, 5.46, 2.38, CARD, CARD_LINE, rounded=True)
    add_text(sl, 7.50, 1.88, 4.98, 0.34, "Kesme yönü (C deneyi): post vs pre", size=13.5, bold=True, color=NAVY)
    add_rect(sl, 7.50, 2.28, 3.12, 0.34, LIGHT_TEAL, TEAL, rounded=True, radius=0.2)
    add_text(sl, 7.50, 2.28, 3.12, 0.34, "İLK TOKENLER (post — başı tut)", size=8.8, bold=True, color=TEAL, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    add_rect(sl, 10.68, 2.28, 1.80, 0.34, PILL_IDLE, CARD_LINE, rounded=True, radius=0.2)
    add_text(sl, 10.68, 2.28, 1.80, 0.34, "sonu kesilir", size=8.5, color=MUTED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

    ctbl = sl.shapes.add_table(5, 4, Inches(7.50), Inches(2.74), Inches(4.98), Inches(1.26))
    style_table(ctbl.table, [1.56, 1.14, 1.14, 1.14], [
        ["Sınır / Yön", "IMDB", "RT", "TR"],
        ["100 · post", fmt(len_c[0]["imdb_f1"]), fmt(len_c[0]["rt_f1"]), fmt(len_c[0]["tr_f1"])],
        ["100 · pre", fmt(len_c[1]["imdb_f1"]), fmt(len_c[1]["rt_f1"]), fmt(len_c[1]["tr_f1"])],
        ["200 · post ✓", fmt(len_c[2]["imdb_f1"]), fmt(len_c[2]["rt_f1"]), fmt(len_c[2]["tr_f1"])],
        ["200 · pre", fmt(len_c[3]["imdb_f1"]), fmt(len_c[3]["rt_f1"]), fmt(len_c[3]["tr_f1"])],
    ], font_pt=8.9, right_cols={1, 2, 3}, highlight_row=3)

    add_rect(sl, 7.26, 4.28, 5.46, 2.28, CARD, CARD_LINE, rounded=True)
    add_text(sl, 7.50, 4.44, 4.98, 0.34, "3 tohumlu max_len özeti (42, 123, 2024)", size=13.5, bold=True, color=NAVY)
    mtbl = sl.shapes.add_table(5, 6, Inches(7.50), Inches(4.84), Inches(4.98), Inches(1.56))
    style_table(mtbl.table, [1.18, 0.76, 0.76, 0.76, 0.76, 0.76], [
        ["Ölçüt", "50", "100", "200", "300", "500"],
        ["IMDB kes.", "%97,8", "%88,3", "%41,9", "%23,1", "%8,2"],
        ["IMDB F1", "0,754", "0,810", "0,842", "0,855", "0,865"],
        ["TR F1", "0,869", "0,877", "0,880", "0,879", "0,877"],
        ["Süre (sn)", "18,2", "22,0", "32,9", "41,7", "57,4"],
    ], font_pt=8.9, right_cols={1, 2, 3, 4, 5}, highlight_row=3)
    add_notes(sl, "Her max_len ayarını üç farklı tohumla (42, 123, 2024) çalıştırdım. IMDB'de 50'den 500'e çıkınca F1 +11,2 puan arttı ama eğitim süresi 3,15 kat uzadı. Türkçede ise max_len=200 zirve yaptı (0,880), 500'de hafifçe düştü (0,877). Kesme yönünde 100'de pre iyiydi (+1,4 puan), fakat 200'de post üç testin tamamında kazandı.")

    # ==================== SLIDE 13: ÖĞRENME EĞRİLERİ & KARIŞIKLIK (REAL GPU!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Eğitim eğrileri ve matrisler", "Üç mimaride de 1–2. epoch sonrası overfitting; ES korudu", 2, 13)
    sl.shapes.add_picture(str(FIG / "stage4_learning_curves.png"), Inches(0.48), Inches(1.88), width=Inches(7.05))
    sl.shapes.add_picture(str(FIG / "stage7_confusion_matrices.png"), Inches(7.60), Inches(2.04), width=Inches(5.25))

    for i, (big, desc, col) in enumerate([
        ("0,29→0,35", "LSTM doğrulama kaybı Epoch 1 sonrası yükseldi (BiLSTM: 0,28→0,39). EarlyStopping en iyiyi sakladı.", CRIMSON),
        ("325 / 296", "Nabız LSTM TR test hataları (YP / YN): sınıf dağılımı oldukça dengeli (TR F1 0,877).", TEAL),
        ("1.140 / 2.994", "IMDB test hataları (YP / YN): 200 kesme nedeniyle olumluyu kaçırma eğilimi var (duyarlılık 0,759).", NAVY),
    ]):
        cx = 0.62 + i * 4.10
        add_rect(sl, cx, 5.20, 3.86, 1.38, CARD, CARD_LINE, rounded=True)
        add_text(sl, cx + 0.24, 5.34, 3.38, 0.56, big, size=27, bold=True, color=col)
        add_text(sl, cx + 0.24, 5.92, 3.38, 0.56, desc, size=10.6, color=MUTED, line_spacing=1.22)
    add_notes(sl, "Soldaki grafik gerçek GPU eğitiminde LSTM, BiLSTM ve GRU'nun tamamının 1–2. epoch sonrasında ezberlemeye başladığını gösteriyor. EarlyStopping(restore_best_weights=True) kritik rol oynadı. Sağda Nabız LSTM'in karışıklık matrisleri var: Türkçede dengeli (325/296), IMDB'de ise olumsuz tarafa temkinli (1.140/2.994).")

    # ==================== SLIDE 14: ÖZGÜN KATKILAR (REAL PULSE + TR CURVE!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Özgün katkılar", "Gerçek Duygu Nabzı, Erken Karar ve Türkçe öğrenme eğrisi", 3, 14)
    sl.shapes.add_picture(str(FIG / "stage6_duygu_nabzi.png"), Inches(0.55), Inches(1.66), width=Inches(6.28))
    sl.shapes.add_picture(str(FIG / "stage6_tr_learning_curve.png"), Inches(6.98), Inches(1.66), width=Inches(5.78))

    for i, (hdr, col, body) in enumerate([
        ("Erken Karar Deneyi (n=200/dil)", NAVY,
         f"Medyan sabitlenme kelimesi:\n• TR: {fmt(ed['tr']['median_stab_word'],1)} kelime (oran %{fmt(ed['tr']['median_stab_ratio']*100,1)})\n• RT Kısa EN: {fmt(ed['en_rt']['median_stab_word'],1)} kelime (%{fmt(ed['en_rt']['median_stab_ratio']*100,1)})\n• IMDB EN: {fmt(ed['en_imdb']['median_stab_word'],1)} kelime (%{fmt(ed['en_imdb']['median_stab_ratio']*100,1)})"),
        ("Yazım Hatası (Colab GPU LSTM)", TEAL,
         f"• EN %0→%20: {fmt(typo['en_imdb']['pct_0'])} → {fmt(typo['en_imdb']['pct_20'])} (−0,46)\n• TR %0→%20: {fmt(typo['tr']['pct_0'])} → {fmt(typo['tr']['pct_20'])} (−1,14)\n• TR karaktersiz: {fmt(typo['tr']['ascii_no_diacritics'])} (−1,53 puan)\n→ Karakter kaybı %20 hatadan kötü!"),
        ("Olumsuz Bulgu: Yardımcı İroni", CRIMSON,
         f"• Çok görevli ironi başlığı eklendi:\n• TR duygu F1: 0,876 → {fmt(mt_ir['tr_test_sent']['f1'])} (−2,0 puan)\n• SemEval / IronyTR: {fmt(mt_ir['semeval_irony_en_test']['f1'])} / {fmt(mt_ir['ironytr_tr_test']['f1'])}\n→ Tweet alan farkı yüzünden elendi."),
    ]):
        cx = 0.62 + i * 4.10
        add_rect(sl, cx, 4.72, 3.86, 1.88, CARD, CARD_LINE, rounded=True)
        add_rect(sl, cx, 4.72, 3.86, 0.07, col)
        add_text(sl, cx + 0.22, 4.88, 3.42, 0.34, hdr, size=12.4, bold=True, color=col)
        add_text(sl, cx + 0.22, 5.24, 3.42, 1.24, body, size=10.5, color=INK, line_spacing=1.28)
    add_notes(sl, "Sol üstte artık kavramsal değil GERÇEK GPU Duygu Nabzı eğrimiz var: 'sıkıcı'da 0,102'ye çakılıp 'harika'da 0,628'e sıçrıyor ve 'izleyin'de 0,870 ile bitiyor. Sağ üstte Türkçe öğrenme eğrisinde sadece 500 gerçek TR yorumun F1'i 0,455'ten 0,779'a (+32,4 puan) sıçrattığını görüyoruz. Altta Erken Karar (TR 3,0 / IMDB 13,5 kelime), yazım hatası dayanıklılığı ve olumsuz bulgumuz olan yardımcı ironi başlığı yer alıyor.")

    # ==================== SLIDE 15: ZOR YORUMLAR & HATA ANALİZİ (REAL GPU!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "Zor yorumlar ve hata analizi", "Etiket gürültüsü, uzun incelemeler ve ironik emojiler en zor alan", 3, 15)
    add_rect(sl, 0.62, 1.76, 5.75, 4.76, CARD, CARD_LINE, rounded=True)
    add_text(sl, 0.90, 1.98, 5.20, 0.36, "En emin gerçek hatalar (Nabız LSTM)", size=15.5, bold=True, color=CRIMSON)
    add_text(sl, 0.90, 2.38, 5.20, 0.32, "Hatalar 3 grupta: etiket gürültüsü, karışık duygu, uzun kesme:", size=11.0, color=MUTED)
    for i, (q, meta) in enumerate([
        ("“İyi köyü güzel :) … 10/10”", "TR · etiket 0 → tahmin 1 (P = 0,993) · yanlış yıldız"),
        ("“ana konu güzel ama seneryo çok vasat…”", "TR · etiket 1 → tahmin 0 (P = 0,007) · karışık duygu"),
        ("“Now here is a movie… (443 token)”", "EN · etiket 1 → tahmin 0 (P = 0,007) · 200 kesme"),
        ("“Harika film 🤮” (parite testi)", "TR · P = 0,880 · ironik emoji çatışması kaçtı"),
    ]):
        qy = 2.82 + i * 0.72
        add_text(sl, 0.90, qy, 5.20, 0.32, q, size=12.6, bold=True, color=INK)
        add_text(sl, 0.90, qy + 0.31, 5.20, 0.28, meta, size=10.2, color=MUTED)

    add_rect(sl, 0.90, 5.76, 5.20, 0.56, LIGHT_AMBER, AMBER, rounded=True, radius=0.22, line_pt=0.6)
    add_text(sl, 1.06, 5.78, 4.88, 0.52,
             f"3,0 yıldızlı 597 gerçek TR yorum:\n%{fmt(amb['pct_kararsiz_04_06'],2)} kararsız · %{fmt(amb['pct_olumlu_>=06'],1)} olumlu · %{fmt(amb['pct_olumsuz_<=04'],1)} olumsuz",
             size=10.1, bold=True, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.18)

    sl.shapes.add_picture(str(p_hard), Inches(6.62), Inches(1.74), width=Inches(6.10))
    add_text(sl, 6.72, 6.00, 6.00, 0.48,
             "Kararsız bandı [0,40–0,60] doğrulamada seçildi: %93,85 kapsama, doğruluk 0,876 → 0,898 (+2,23 puan). 1 küfürlü satır tablodan çıkarıldı.",
             size=10.1, italic=True, color=MUTED)
    add_notes(sl, "En yüksek güvenli 25 hatayı incelediğimde Türkçe tarafında kullanıcının olumlu yazıp düşük yıldız verdiği etiket hataları, İngilizcede ise 411–999 kelimelik uzun incelemeler öne çıktı. Sağdaki gerçek GPU grafiğinde İngilizce olumsuzluk (0,673) en zayıf, Türkçe emoji (0,894) en güçlü zor kategori.")

    # ==================== SLIDE 16: YOUTUBE & MOBİL (REAL 4.22 MB!) ====================
    sl = prs.slides.add_slide(blank)
    add_header(sl, "YouTube ve mobil uygulama", "Film Nabzı: 4,22 MB TFLite model telefonda internetsiz çalışıyor", 4, 16)
    draw_phone_card(sl, 0.62, 1.80, 2.02, 3.65, "Analiz & Nabız", NAVY, "Uçak Modu · Çevrimdışı", [
        "Dil: Türkçe (otomatik)",
        "Sonuç: Olumlu / Kararsız",
        "Animasyonlu Duygu Nabzı",
        "Etkili kelimeler vurgusu",
        "İroni ve emoji uyarısı",
    ])
    draw_phone_card(sl, 2.82, 1.80, 2.02, 3.65, "YouTube Analizi", TEAL, "watch · shorts · youtu.be", [
        "Canlı (Colab Inception):",
        "30 yorum → 8+ / 14? / 8−",
        "Kayıtlı demo videoları:",
        "Interstellar 120 · Incep. 119",
        "Ayla 52 · G.O.R.A. 6",
    ])
    draw_phone_card(sl, 5.02, 1.80, 2.02, 3.65, "Lab & Geçmiş", BLUE, "Etkileşimli Demo", [
        "Modeli Kandır (skorlu)",
        "Kelimeyi Değiştir (anlık)",
        "Açık / koyu tema",
        "Geçmiş ve Hakkında",
        "flutter test: 5/5 geçti",
    ])
    add_text(sl, 0.62, 5.58, 6.42, 0.90,
             "Temsilî ekran düzeni (gerçek telefon görüntüleriyle güncellenecektir). YouTube yorum çekici MIT lisanslı youtube-comment-downloader ile akademik prototipte çalışır; ticari kullanım için ayrı resmi Data API v3 modülü hazırdır.",
             size=10.3, italic=True, color=MUTED, line_spacing=1.28)

    for i, (big, desc, col) in enumerate([
        (f"{fmt(tfl_dyn['size_mb'], 2)} MB", f"Dinamik 8-bit TFLite ({fmt(tfl_fp32['size_mb'], 2)} MB'tan −%72,5)", BLUE),
        (f"{fmt(tfl_dyn['latency_ms_per_review'], 2)} ms", "yorum başına ortalama CPU hızı (2,45× hızlanma)", TEAL),
        ("0,00000027", "LastValidStep ile mask_zero Keras farkı (saf builtins)", NAVY),
        (f"maks {fmt(max_par_diff, 5)}", f"25 yorum parite farkı · 300 test: 0,860 Acc / 0,855 F1", INK),
    ]):
        cy = 1.80 + i * 1.00
        add_rect(sl, 7.36, cy, 5.36, 0.86, CARD, CARD_LINE, rounded=True)
        add_text(sl, 7.56, cy + 0.08, 2.28, 0.70, big, size=20.0 if i == 2 else 21.5, bold=True, color=col, anchor=MSO_ANCHOR.MIDDLE)
        add_text(sl, 9.86, cy + 0.08, 2.70, 0.70, desc, size=10.5, color=INK, anchor=MSO_ANCHOR.MIDDLE, line_spacing=1.22)

    add_rect(sl, 7.36, 5.84, 5.36, 0.68, LIGHT_AMBER, AMBER, rounded=True, radius=0.2, line_pt=0.7)
    add_text(sl, 7.56, 5.88, 4.98, 0.60,
             "APK: GitHub Actions (build_apk.yml, anahtarsız) hazır. Push öncesi yerel 4,22 MB .tflite dosyasını mobile_app/assets/models/ içine kopyala!",
             size=9.7, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    add_notes(sl, "Colab GPU'daki 30k sözlüklü son LSTM modelimiz dinamik 8-bit nicemlemeyle 15,34 MB'tan 4,22 MB'a indi (-%72,5) ve 300 dengeli testte sıfır kayıp (0,860 doğruluk / 0,855 F1) verdi. 25 yorumluk Keras-TFLite parite testinde maksimum fark 0,00112 çıktı. Canlı YouTube denemesinde Inception'dan gelen 30 yorumun 14'ünün kararsız çıkması eşik tasarımımızı doğruladı.")

    # ==================== SLIDE 17: DARK CLOSING ====================
    sl = prs.slides.add_slide(blank)
    set_bg(sl, BG_DARK)
    if logo.exists():
        sl.shapes.add_picture(str(logo), Inches(0.75), Inches(0.58), width=Inches(1.05))
    add_text(sl, 2.00, 0.68, 9.5, 0.36, "SONUÇ VE CANLI GÖSTERİM", size=11, bold=True, color=RGBColor(0x6E, 0xA8, 0xFE))
    add_text(sl, 2.00, 1.00, 10.5, 0.65, "Teşekkürler — Dört soruya dört somut cevap", size=28, bold=True, color=WHITE)

    for i, (k, b, d) in enumerate([
        ("01 · Genişletme", "0,423 → 0,883", "D4 TR F1 (+46,0 puan); D_KONTROL (aynı boyut): 0,860."),
        ("02 · Uzunluk", "230 / 41 / 19", "IMDB, TR ve RT ort. token; max_len=200 iki dilli zirve."),
        ("03 · Özgün Katkı", "TR 3,0 / EN 13,5", "Erken Karar medyan kelime; ASCII kaybı −1,53 puan."),
        ("04 · Çevrimdışı Mobil", "4,22 MB · 1,27 ms", "−%72,5 boyut, sıfır F1 kaybı, parite maks 0,00112."),
    ]):
        cx = 0.75 + i * 3.01
        add_rect(sl, cx, 2.02, 2.80, 1.98, RGBColor(0x1D, 0x31, 0x4E), RGBColor(0x2E, 0x4A, 0x70), rounded=True)
        add_text(sl, cx + 0.22, 2.22, 2.36, 0.30, k, size=11, bold=True, color=RGBColor(0x6E, 0xA8, 0xFE))
        add_text(sl, cx + 0.22, 2.58, 2.36, 0.56, b, size=20.0, bold=True, color=WHITE)
        add_text(sl, cx + 0.22, 3.18, 2.36, 0.68, d, size=10.8, color=LIGHT_TXT, line_spacing=1.24)

    add_rect(sl, 0.75, 4.30, 7.65, 2.15, RGBColor(0x1D, 0x31, 0x4E), RGBColor(0x2E, 0x4A, 0x70), rounded=True)
    add_text(sl, 1.02, 4.50, 7.10, 0.36, "2–3 dakikalık uçak modu canlı gösterim akışı", size=14.5, bold=True, color=WHITE)
    add_text(sl, 1.02, 4.94, 7.10, 1.36,
             "• 0:00 – 0:45  Analiz ekranı: “İlk başta sıkıcı ama sonu harika” ve “IŞIK harika ama senaryo kötü” → canlı Duygu Nabzı.\n"
             "• 0:45 – 1:30  Lab sekmesi: Kelimeyi Değiştir ile nabzın anlık değişimi ve “Harika film 🤮” sınır testi.\n"
             "• 1:30 – 2:30  YouTube sekmesi: Önbellekli Inception (119) ve Ayla (52) analizleri ve Film Karnesi.",
             size=11.6, color=LIGHT_TXT, line_spacing=1.34)

    add_rect(sl, 8.65, 4.30, 3.93, 2.15, RGBColor(0x1D, 0x31, 0x4E), RGBColor(0x2E, 0x4A, 0x70), rounded=True)
    add_text(sl, 8.92, 4.50, 3.40, 0.36, "Yedek plan & teslim", size=14.5, bold=True, color=WHITE)
    add_text(sl, 8.92, 4.94, 3.40, 1.36,
             "• Yedek ekran kaydı: aynı 3 senaryo önceden 150 sn video olarak saklanır.\n"
             "• Yorumlu Colab (.ipynb), PDF (10 s.), PPTX (17 slayt), 20 soru ve GitHub hazır.\n"
             "• Sorularınızı alabilirim.",
             size=11.4, color=LIGHT_TXT, line_spacing=1.34)
    add_notes(sl, "Dinlediğiniz için teşekkürler. Tüm deneyler Google Colab Pro GPU üzerinde tamamlandı, hiçbir tahmini veya eksik metrik kalmadı. Şimdi telefonumu uçak moduna alıp 2-3 dakikalık canlı demoyu gösterebilirim; sorun olursa yedek ekran kaydım hazır.")

    prs.save(str(OUT_PPTX))
    print(f"PPTX generated: {OUT_PPTX} ({len(prs.slides)} slides, {OUT_PPTX.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
