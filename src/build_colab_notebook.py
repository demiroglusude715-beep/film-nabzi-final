"""Build the complete, self-contained, 'Tümünü çalıştır' Google Colab Pro notebook
for Film Nabzı (Atatürk Üniversitesi — Derin Öğrenme Final Projesi, Proje 5).

Every markdown cell is written in plain Turkish, first-person singular ('ben'),
explaining concrete decisions and avoiding clichés/emojis.

When executed on Colab Pro GPU, the notebook produces `film_nabzi_results.zip`
containing:
- `results.json` (all real metrics, ablations, length experiments, pulse stats,
  early-decision metrics, TR learning curve, typo robustness, transformer metrics,
  25 grouped misclassifications, TFLite quantization comparisons, parity checks)
- `film_nabzi_lstm_fp32.tflite`, `film_nabzi_lstm_dynamic.tflite`, `film_nabzi_lstm_fp16.tflite`
- `vocab.json`, `preprocessing_config.json`, `thresholds.json`, `parity_test_25.json`
- `figures/*.png` (all charts generated from real GPU runs)
"""

from __future__ import annotations

from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent.parent
NB_PATH = ROOT / "notebooks" / "Film_Nabzi_Colab_Pro.ipynb"
NB_PATH.parent.mkdir(parents=True, exist_ok=True)


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip() + "\n")


def code(src: str):
    return nbf.v4.new_code_cell(src.strip() + "\n")


def build() -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12"},
        "accelerator": "GPU",
    }

    cells = []

    cells.append(md("""
# Film Nabzı: İki Dilli Film Yorumlarında Duygu Analizi, Metin Uzunluğu Etkisi ve Duygu Nabzı

- **Kurum:** Atatürk Üniversitesi, Veri Bilimi ve Analitiği Bölümü
- **Ders:** Derin Öğrenme Dersi Final Projesi (Proje 5)
- **Öğrenci:** Sude Demiroğlu (`243303024`)
- **Öğretim Üyesi:** Mahmut Ensar GÖKTAŞ
- **Çerçeve:** Keras / TensorFlow (ana modeller ve mobil TFLite/LiteRT aktarımı) + Hugging Face `Trainer` (çok dilli transformer karşılaştırması)

Bu not defterini Google Colab Pro üzerinde "Çalışma zamanı -> Tümünü çalıştır" komutuyla baştan sona koşacak biçimde hazırladım. Eğitimler tamamlandığında tüm metrikleri, grafikleri, 25 adet gruplanmış gerçek hatayı, mobil TFLite modellerini, sözlüğü ve uygulama doğrulama dosyasını tek bir `film_nabzi_results.zip` dosyasına paketliyorum ve otomatik indiriyorum.

**Çalıştırma notu:** Hızlı mod (`FAST_DEBUG = False`) varsayılan olarak tam Colab Pro GPU deneylerini yürütür. Sadece kod akışını denemek istersen `FAST_DEBUG = True` yapabilirsin; ancak teslimdeki tüm sayılar mutlaka `FAST_DEBUG = False` koşumundan gelmelidir.
"""))

    cells.append(code("""
# Hücre 1: Gerekli paketlerin kurulumu ve ortam/GPU kontrolü
!pip install -q datasets transformers accelerate sentencepiece sacremoses scikit-learn matplotlib seaborn pandas pyarrow tabulate youtube-comment-downloader

import os, sys, json, re, html, time, random, hashlib, zipfile, unicodedata
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

SEED = 42
FAST_DEBUG = False  # Teslim koşumunda False bırakıyorum.
MAX_LEN_DEFAULT = 200
VOCAB_SIZE = 30000
SEEDS_LEN_EXP = [42, 123, 2024] if not FAST_DEBUG else [42]

os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# Çıktı dizinlerini oluşturuyorum.
OUT_DIR = Path("film_nabzi_out")
FIG_DIR = OUT_DIR / "figures"
MOD_DIR = OUT_DIR / "models"
for d in [OUT_DIR, FIG_DIR, MOD_DIR]:
    d.mkdir(parents=True, exist_ok=True)

gpus = tf.config.list_physical_devices("GPU")
print("TensorFlow:", tf.__version__, "| Keras:", keras.__version__)
print("GPU aygıtları:", gpus)
if not gpus:
    print("UYARI: GPU algılanmadı. Çalışma zamanı -> Çalışma zamanı türünü değiştir -> GPU seçin.")
"""))

    cells.append(md("""
## 0. Ortak Ön İşleme Modülü (Not Defteri ve Mobil Uygulama İçin Birebir Aynı)

Türkçe ve İngilizce yorumları aynı tek yönlü LSTM modelinde işlerken en çok dikkat ettiğim konu büyük/küçük harf dönüşümü oldu. Standart Python `.lower()` çağrısı Türkçedeki `I` harfini `i`, `İ` harfini ise `i\\u0307` (birleşik noktalı) biçimine çevirip sözlük eşleşmesini bozuyor. Öte yandan İngilizce `I` ve `IMDB` sözcüklerinin `ı`/`ımdb` olmaması gerekiyor. Bu yüzden önce dil tespiti yapıp sonra uygun küçük harf kuralını uyguluyorum. Emojileri silmiyorum; küçük harfli ASCII `emoji_*` belirteçlerine dönüştürüyorum ki emojiyle tersine dönen yorumlarda (ör. `Harika film 🤮`) bilgi kaybolmasın ve Türkçe küçültme `I` harfini `ı` yaparak belirteçleri ikiye bölmesin.

Aynı kurallar Flutter uygulamasındaki `text_preprocessor.dart` dosyasında birebir yer alıyor.
"""))

    cells.append(code("""
# Hücre 2: Kanonik TR/EN ön işleme fonksiyonları (mobil uygulama ile birebir aynı)
TR_UPPER_TO_LOWER = str.maketrans({
    "İ": "i", "I": "ı", "Ş": "ş", "Ğ": "ğ", "Ü": "ü", "Ö": "ö", "Ç": "ç",
})
EMOJI_TOKEN_MAP = {
    "👍": " emoji_thumbs_up ", "👎": " emoji_thumbs_down ", "❤": " emoji_heart ",
    "❤️": " emoji_heart ", "😍": " emoji_heart_eyes ", "🥰": " emoji_love ",
    "🔥": " emoji_fire ", "💯": " emoji_hundred ", "👏": " emoji_clap ",
    "⭐": " emoji_star ", "🌟": " emoji_star ", "🤩": " emoji_star_eyes ",
    "😊": " emoji_smile ", "😁": " emoji_grin ", "😀": " emoji_grin ",
    "😄": " emoji_smile ", "😎": " emoji_cool ", "🙏": " emoji_pray ",
    "👌": " emoji_ok ", "🎉": " emoji_party ", "🤣": " emoji_rofl ",
    "😂": " emoji_laugh ", "😭": " emoji_sob ", "😢": " emoji_cry ",
    "😞": " emoji_disappointed ", "😔": " emoji_sad ", "😡": " emoji_angry ",
    "🤬": " emoji_curse ", "🤮": " emoji_vomit ", "🤢": " emoji_nauseated ",
    "💩": " emoji_poop ", "😴": " emoji_sleep ", "🥱": " emoji_yawn ",
    "😐": " emoji_neutral ", "😒": " emoji_unamused ", "🙄": " emoji_eye_roll ",
    "🤡": " emoji_clown ", "💀": " emoji_skull ", "🤦": " emoji_facepalm ",
    "🤷": " emoji_shrug ", "💔": " emoji_broken_heart ", "😤": " emoji_frustrated ",
    "😬": " emoji_cringe ", "🫠": " emoji_melt ",
}
EMOTICON_PATTERNS = [
    (re.compile(r"(?<!\\w)(?:[:;=][-']?[)D\\]pP]+)(?!\\w)"), " emoji_smile "),
    (re.compile(r"(?<!\\w)(?:[:;=][-']?[(/\\[]+)(?!\\w)"), " emoji_sad "),
    (re.compile(r"(?<!\\w)<3(?!\\w)"), " emoji_heart "),
]
TR_CHARS = set("çğıöşüÇĞİÖŞÜ")
TR_STOP_HINTS = {
    "bir", "ve", "bu", "çok", "cok", "film", "filmi", "filmin", "güzel", "guzel",
    "kötü", "kotu", "ama", "değil", "degil", "hiç", "hic", "daha", "gibi", "ile",
    "için", "icin", "olan", "olmuş", "olmus", "bence", "gerçekten", "gercekten",
    "izledim", "izleyin", "izlemeyin", "zaman", "kadar", "sadece", "berbat",
    "harika", "mükemmel", "mukemmel", "fena", "sıkıcı", "sikici", "senaryo",
    "oyunculuk", "yönetmen", "yonetmen", "de", "da", "mi", "mı", "mu", "mü",
}
EN_STOP_HINTS = {
    "the", "and", "is", "was", "are", "were", "this", "that", "movie", "film",
    "with", "for", "not", "but", "you", "have", "from", "they", "it", "its",
    "very", "good", "bad", "great", "boring", "acting", "story", "watch",
    "would", "could", "there", "about", "what", "when", "who", "all", "one",
    "like", "just", "really", "best", "worst", "dont", "don't", "didn't",
}
_HTML_BR_RE = re.compile(r"<\\s*br\\s*/?\\s*>", re.IGNORECASE)
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_URL_RE = re.compile(r"https?://\\S+|www\\.\\S+", re.IGNORECASE)
_MENTION_RE = re.compile(r"@\\w+")
_REPEAT_CHAR_RE = re.compile(r"(.)\\1{2,}")
_PUNCT_KEEP_RE = re.compile(r"([!?])")
_ALLOWED_RE = re.compile(r"[^a-zA-Z0-9çğıöşüÇĞİÖŞÜ_\\s!?']")
_MULTI_SPACE_RE = re.compile(r"\\s+")

def detect_language(text):
    if not text or not text.strip():
        return "unknown"
    tr_chars = sum(1 for ch in text if ch in TR_CHARS)
    words = re.findall(r"[a-zçğıöşü']+", text.translate(TR_UPPER_TO_LOWER).lower())
    if not words:
        return "unknown"
    tr_h = sum(1 for w in words if w in TR_STOP_HINTS)
    en_h = sum(1 for w in words if w in EN_STOP_HINTS)
    if tr_chars >= 1 and tr_h >= en_h:
        if en_h >= 2 and en_h >= tr_h * 0.6:
            return "mixed"
        return "tr"
    if tr_h > 0 and en_h > 0 and min(tr_h, en_h) >= 1 and abs(tr_h - en_h) <= 1:
        return "mixed"
    if tr_h > en_h:
        return "tr"
    if en_h > tr_h:
        return "en"
    return "tr" if tr_chars >= 1 else "en"

def turkish_lower(text, lang="auto"):
    if lang == "en":
        return text.replace("İ", "i").lower().replace("\\u0307", "")
    if lang == "tr":
        return text.translate(TR_UPPER_TO_LOWER).lower().replace("\\u0307", "")
    if detect_language(text) == "tr":
        return text.translate(TR_UPPER_TO_LOWER).lower().replace("\\u0307", "")
    return text.replace("İ", "i").lower().replace("\\u0307", "")

_EMOJI_KEYS_SORTED = sorted(EMOJI_TOKEN_MAP.keys(), key=len, reverse=True)
_EMOJI_RE = re.compile("|".join(re.escape(k) for k in _EMOJI_KEYS_SORTED))

def clean_text(text, lang="auto", preserve_emoji=True):
    if text is None:
        return ""
    s = unicodedata.normalize("NFC", str(text))
    s = html.unescape(s)
    s = _HTML_BR_RE.sub(" ", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = turkish_lower(s, lang=lang)
    if preserve_emoji:
        if not s.isascii():
            s = _EMOJI_RE.sub(lambda m: EMOJI_TOKEN_MAP[m.group(0)], s)
        if ":" in s or ";" in s or "=" in s or "<3" in s:
            for pat, tok in EMOTICON_PATTERNS:
                s = pat.sub(tok, s)
    s = _REPEAT_CHAR_RE.sub(r"\\1\\1", s)
    s = _PUNCT_KEEP_RE.sub(r" \\1 ", s)
    s = _ALLOWED_RE.sub(" ", s).replace("'", "")
    return _MULTI_SPACE_RE.sub(" ", s).strip()

def strip_tr_diacritics(text):
    return text.translate(str.maketrans("çğıöşüÇĞİÖŞÜ", "cgiosuCGIOSU"))

def inject_typos(text, rate=0.08, seed_rng=None):
    r = seed_rng or random.Random(SEED)
    nb_map = {"a":"se","e":"rw","i":"uoı","ı":"iu","o":"ıp","ö":"çp","u":"yü","ü":"uı","s":"ad","ş":"sl","c":"xvç","ç":"cö","g":"fğh","ğ":"gp","n":"bm","m":"n","k":"jl","l":"kş","t":"ry","r":"et","b":"vn","d":"sf"}
    out = []
    for w in text.split():
        if len(w) <= 3 or r.random() > rate or not w.isalpha():
            out.append(w); continue
        cs = list(w)
        op = r.choice(["swap", "drop", "sub"])
        i = r.randint(1, len(cs) - 2)
        if op == "swap" and len(cs) >= 4:
            cs[i], cs[i+1] = cs[i+1], cs[i]
        elif op == "drop":
            cs.pop(i)
        else:
            cs[i] = r.choice(nb_map.get(cs[i].lower(), "aei"))
        out.append("".join(cs))
    return " ".join(out)

# Hızlı Türkçe harf/emoji doğrulaması
assert "ışık" in clean_text("IŞIK harika <br /> 👍", lang="tr")
assert "emoji_thumbs_up" in clean_text("IŞIK harika <br /> 👍", lang="tr")
assert "emoji_vomit" in clean_text("Harika film 🤮", lang="tr")
assert "imdb" in clean_text("IMDB movie", lang="en")
print("Ön işleme doğrulamaları geçti.")
"""))

    cells.append(md("""
## Aşama 1: IMDB 50.000 Ham Yorum Analizi

İlk olarak Proje 5'in temel veri seti olan `stanfordnlp/imdb` (Maas vd., 2011) ham 50.000 yorumunu yüklüyorum. Eğitim/test ayrımındaki sınıf dengesi, eksik değerler, HTML `<br />` kalıntıları, birebir tekrarlar ve eğitim–test çakışmalarını doğrudan kodla ölçüyorum.
"""))

    cells.append(code("""
# Hücre 3: IMDB 50k ham veri yükleme ve keşifsel analiz
from datasets import load_dataset

imdb_ds = load_dataset("stanfordnlp/imdb")
imdb_tr_raw = imdb_ds["train"].to_pandas()
imdb_te_raw = imdb_ds["test"].to_pandas()
imdb_tr_raw["orig_split"] = "train"
imdb_te_raw["orig_split"] = "test"
imdb_all = pd.concat([imdb_tr_raw, imdb_te_raw], ignore_index=True)

br_re = re.compile(r"<\\s*br\\s*/?\\s*>", re.IGNORECASE)
has_br = imdb_all["text"].str.contains(br_re, regex=True)
cross_dup = len(set(imdb_tr_raw["text"]) & set(imdb_te_raw["text"]))
imdb_all["clean_text"] = imdb_all["text"].map(lambda x: clean_text(x, lang="en"))
imdb_lens = imdb_all["clean_text"].str.split().str.len().to_numpy()

stage1_stats = {
    "total": int(len(imdb_all)),
    "train_raw": int(len(imdb_tr_raw)),
    "test_raw": int(len(imdb_te_raw)),
    "exact_dups_total": int(imdb_all.duplicated(subset=["text"]).sum()),
    "cross_split_exact_overlaps": int(cross_dup),
    "html_br_reviews": int(has_br.sum()),
    "html_br_pct": round(float(has_br.mean() * 100), 2),
    "clean_len_median": float(np.median(imdb_lens)),
    "clean_len_mean": round(float(np.mean(imdb_lens)), 2),
    "clean_len_p95": float(np.percentile(imdb_lens, 95)),
    "trunc_pct": {str(L): round(float((imdb_lens > L).mean() * 100), 2) for L in [50, 100, 200, 300, 500]},
}
print(json.dumps(stage1_stats, ensure_ascii=False, indent=2))

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].hist(np.clip(imdb_lens[imdb_all["label"]==1], 0, 1000), bins=40, alpha=0.6, label="Olumlu", color="#2B7A78")
axes[0].hist(np.clip(imdb_lens[imdb_all["label"]==0], 0, 1000), bins=40, alpha=0.5, label="Olumsuz", color="#B83B5E")
for L in [50, 100, 200, 300, 500]:
    axes[0].axvline(L, color="#183153", linestyle=":", linewidth=1)
axes[0].set_title("IMDB Temiz Token Uzunluğu Dağılımı")
axes[0].set_xlabel("Token sayısı (1000'de kırpıldı)")
axes[0].legend()

L_list = [50, 100, 200, 300, 500]
axes[1].bar([str(x) for x in L_list], [stage1_stats["trunc_pct"][str(x)] for x in L_list], color="#183153")
axes[1].set_title("max_len Sınırına Göre Kesilen Yorum Oranı (%)")
axes[1].set_xlabel("max_len")
axes[1].set_ylim(0, 108)
plt.tight_layout()
plt.savefig(FIG_DIR / "stage1_imdb.png", dpi=150)
plt.show()
"""))

    cells.append(md("""
## Aşama 2: İki Dilli Veri Genişletme, Sızıntısız Ayrım ve Makine Çevirisi

Türkçe film yorumu için üç açık erişimli veri setini lisans, içerik ve çakışma açısından karşılaştırdım:

1. **`TFLai/turkish_movie_sentiment`** (`CC0-1.0`): Beyazperde kaynaklı 83.227 gerçek film yorumu, 0,5–5,0 yıldız. Ana kaynak olarak seçtim.
2. **`turkish-nlp-suite/beyazperde-top-300-movie-reviews`** (`CC-BY-SA-4.0`, Altinok, ACL 2023): 4.380 gerçek film yorumu. TFLai ile birebir çakışanlar temizlenerek eklendi.
3. **`winvoker/turkish-sentiment-analysis-dataset` (`HUMIR` alt kümesi)** (`CC-BY-SA-4.0`, Ucan vd., 2016): İncelediğimde `HUMIR` altında 53.400 film yorumuyla birlikte 11.600 **otel yorumunun (`otelpuan.com`)** etiketsiz karıştığını tespit ettim. Bu yüzden otel anahtar kelimelerini dışlayıp film anahtar kelimesi şartı koyarak sıkı filtreyle yalnızca olumsuz sınıf dengelemesinde yararlandım.

**Puan eşiği gerekçesi:** 0,5–2,0 yıldız aralığını olumsuz (`0`), 4,0–5,0 yıldız aralığını olumlu (`1`) olarak etiketledim. Aradaki 2,5–3,9 bandı karışık ve belirsiz değerlendirmeler içerdiğinden ikili sınıflandırma eğitimine/testine dahil etmedim (3,0 yıldızlı 600 gerçek yorumu "kararsız" eşik gözlemi için ayrıca ayırdım).

**Sızıntı engeli:** Tüm kaynaklarda normalize edilmiş metin ve 120 karakterlik önek anahtarıyla tekrarları temizledim. `en_test` ve `tr_test` kilitlendikten sonra **yalnızca `en_train`** alt kümesinden 6.000 yorumu açık kaynaklı `Helsinki-NLP/opus-mt-tc-big-en-tr` (`CC-BY-4.0`, Tiedemann & Thottingal, 2020) modeliyle Türkçeye çeviriyorum. Böylece bir yorum ile çevirisi asla farklı bölümlere düşemiyor.
"""))

    cells.append(code("""
# Hücre 4: Türkçe veri setlerini yükleme, otel filtresi, sızıntısız train/val/test ayrımı
from sklearn.model_selection import train_test_split

def norm_key(t):
    return re.sub(r"[^a-z0-9çğıöşü]", "", clean_text(t, lang="auto", preserve_emoji=False))

def prefix_key(t, n=120):
    nk = norm_key(t)
    return nk[:n] if len(nk) >= 40 else nk

# IMDB temiz ayrım (test orijinal sınırda kilitli)
imdb_all["norm_key"] = imdb_all["text"].map(norm_key)
conf_en = set(imdb_all.groupby("norm_key")["label"].nunique().pipe(lambda s: s[s > 1]).index)
imdb_all = imdb_all[~imdb_all["norm_key"].isin(conf_en)].copy()
en_test_df = imdb_all[imdb_all["orig_split"]=="test"].drop_duplicates(subset=["norm_key"]).copy()
en_test_keys = set(en_test_df["norm_key"])
en_train_pool = imdb_all[(imdb_all["orig_split"]=="train") & (~imdb_all["norm_key"].isin(en_test_keys))].drop_duplicates(subset=["norm_key"]).copy()
en_train_df, en_val_df = train_test_split(en_train_pool, test_size=0.15, random_state=SEED, stratify=en_train_pool["label"])

def fmt(df, lang, source, method, split):
    return pd.DataFrame({
        "pair_id": [f"{lang}_{hashlib.md5(k.encode()).hexdigest()[:12]}" for k in df["norm_key"]],
        "text": df["text"].astype(str).values,
        "clean_text": df["clean_text"].values,
        "label": df["label"].astype(int).values,
        "lang": lang, "source": source, "method": method, "split": split,
    })

en_train = fmt(en_train_df, "en", "imdb", "original", "train")
en_val   = fmt(en_val_df,   "en", "imdb", "original", "val")
en_test  = fmt(en_test_df,  "en", "imdb", "original", "test")

# 2. İngilizce film yorumu veri seti: Rotten Tomatoes kısa yorumlar (Pang & Lee, ACL 2005)
rt_ds = load_dataset("cornell-movie-review-data/rotten_tomatoes")
def fmt_rt(split_key, split_name, blocked):
    d = rt_ds[split_key].to_pandas()
    d["norm_key"] = d["text"].map(norm_key)
    d = d[(d["norm_key"].str.len() >= 3) & (~d["norm_key"].isin(blocked))].drop_duplicates("norm_key").copy()
    d["clean_text"] = d["text"].map(lambda x: clean_text(x, lang="en"))
    return fmt(d, "en", "rotten_tomatoes", "original", split_name), set(d["norm_key"])

en_all_imdb_keys = set(imdb_all["norm_key"])
en_rt_test, rt_k_te = fmt_rt("test", "test", en_all_imdb_keys)
en_rt_val,  rt_k_va = fmt_rt("validation", "val", en_all_imdb_keys | rt_k_te)
en_rt_train, _      = fmt_rt("train", "train", en_all_imdb_keys | rt_k_te | rt_k_va)
print(f"Rotten Tomatoes (2. EN film seti): train={len(en_rt_train)}, val={len(en_rt_val)}, test={len(en_rt_test)}")

# Türkçe kaynaklar
tflai_df = load_dataset("TFLai/turkish_movie_sentiment")["train"].to_pandas()
tflai_df["star"] = tflai_df["point"].map(lambda v: float(str(v).strip().replace(",", ".")))
tflai_df["text"] = tflai_df["comment"].astype(str).str.strip()
tflai_df["source"] = "tflai_beyazperde"

bp_ds = load_dataset("turkish-nlp-suite/beyazperde-top-300-movie-reviews")
bp_df = pd.concat([bp_ds[s].to_pandas() for s in bp_ds.keys()], ignore_index=True)
bp_df["text"] = bp_df["text"].astype(str).str.strip()
bp_df["source"] = "bp300_acl2023"

win_ds = load_dataset("winvoker/turkish-sentiment-analysis-dataset")
win_df = pd.concat([win_ds["train"].to_pandas(), win_ds["test"].to_pandas()], ignore_index=True)
hum = win_df[win_df["dataset"].astype(str).str.upper() == "HUMIR"].copy()
hum["text"] = hum["text"].astype(str).str.strip()
hum["label"] = hum["label"].map({"Positive": 1, "Negative": 0})
hum = hum.dropna(subset=["label"]).copy()
hum["label"] = hum["label"].astype(int)
hum["source"] = "humir_movie_filtered"

hotel_re = re.compile(r"\\b(?:otel|oteli|otelde|otelin|oda|odalar|kahvaltı|kahvalti|resepsiyon|havuz|yemek|yemekleri|temizlik|personel|konaklama|tatil|spa|plaj|deniz|pansiyon|animasyon|balayı|balayi)\\b", re.I)
movie_re = re.compile(r"\\b(?:film|filmi|filmin|filmler|filmde|oyuncu|oyuncular|oyunculuk|senaryo|yönetmen|yonetmen|sahne|sahneler|sinema|izledim|izleyin|izlemeyin|kurgu|karakter|efekt|müzik|muzik|yapım|başrol|fragman|dizi|imdb|oscar)\\b", re.I)
hum_clean = hum[hum["text"].str.contains(movie_re, regex=True) & ~hum["text"].str.contains(hotel_re, regex=True)].copy()

tflai_bin = tflai_df[(tflai_df["star"] <= 2.0) | (tflai_df["star"] >= 4.0)].copy()
tflai_bin["label"] = (tflai_bin["star"] >= 4.0).astype(int)
bp_bin = bp_df[(bp_df["star"] <= 2.0) | (bp_df["star"] >= 4.0)].copy()
bp_bin["label"] = (bp_bin["star"] >= 4.0).astype(int)

# Belirsiz 3.0 yıldızlı Türkçe yorumlar ("kararsız" analizi için)
ambig_3 = tflai_df[tflai_df["star"] == 3.0].sample(n=min(600, (tflai_df["star"]==3.0).sum()), random_state=SEED).copy()
ambig_3["clean_text"] = ambig_3["text"].map(lambda x: clean_text(x, lang="tr"))

merged_tr = pd.concat([tflai_bin[["text","label","source"]], bp_bin[["text","label","source"]], hum_clean[["text","label","source"]]], ignore_index=True)
merged_tr["norm_key"] = merged_tr["text"].map(norm_key)
merged_tr["shingle_key"] = merged_tr["text"].map(prefix_key)
merged_tr = merged_tr[merged_tr["norm_key"].str.len() >= 3].copy()
conf_tr = set(merged_tr.groupby("norm_key")["label"].nunique().pipe(lambda s: s[s > 1]).index)
merged_tr = merged_tr[~merged_tr["norm_key"].isin(conf_tr)].drop_duplicates("norm_key").drop_duplicates("shingle_key").copy()
merged_tr["clean_text"] = merged_tr["text"].map(lambda x: clean_text(x, lang="tr"))
merged_tr = merged_tr[merged_tr["clean_text"].str.len() > 0].copy()

star_pool = merged_tr[merged_tr["source"].isin(["tflai_beyazperde", "bp300_acl2023"])]
te_neg = star_pool[star_pool["label"]==0].sample(2500, random_state=SEED)
te_pos = star_pool[star_pool["label"]==1].sample(2500, random_state=SEED)
tr_test_df = pd.concat([te_neg, te_pos]).sample(frac=1, random_state=SEED)
tr_te_keys, tr_te_sh = set(tr_test_df["norm_key"]), set(tr_test_df["shingle_key"])

rem = merged_tr[(~merged_tr["norm_key"].isin(tr_te_keys)) & (~merged_tr["shingle_key"].isin(tr_te_sh))].copy()
rem_n = rem[rem["label"]==0].assign(p=rem[rem["label"]==0]["source"].ne("humir_movie_filtered").astype(int)).sort_values("p", ascending=False).drop(columns=["p"])
rem_p = rem[rem["label"]==1].assign(p=rem[rem["label"]==1]["source"].ne("humir_movie_filtered").astype(int)).sort_values("p", ascending=False).drop(columns=["p"])
n_bal = min(len(rem_n), len(rem_p), 22000)
bal_rem = pd.concat([rem_n.head(n_bal), rem_p.head(n_bal)]).sample(frac=1, random_state=SEED)
tr_train_df, tr_val_df = train_test_split(bal_rem, test_size=0.15, random_state=SEED, stratify=bal_rem["label"])

def fmt_tr(df, split):
    return pd.DataFrame({
        "pair_id": [f"tr_{hashlib.md5(k.encode()).hexdigest()[:12]}" for k in df["norm_key"]],
        "text": df["text"].astype(str).values,
        "clean_text": df["clean_text"].values,
        "label": df["label"].astype(int).values,
        "lang": "tr", "source": df["source"].values, "method": "original", "split": split,
    })

tr_train = fmt_tr(tr_train_df, "train")
tr_val   = fmt_tr(tr_val_df,   "val")
tr_test  = fmt_tr(tr_test_df,  "test")

# Sızıntı kontrolleri
assert len(set(en_train["pair_id"]) & set(en_test["pair_id"])) == 0
assert len(set(tr_train["pair_id"]) & set(tr_test["pair_id"])) == 0
assert len(set(tr_val["pair_id"]) & set(tr_test["pair_id"])) == 0

data_counts = {
    "en_train": len(en_train), "en_val": len(en_val), "en_test": len(en_test),
    "en_rt_train": len(en_rt_train), "en_rt_val": len(en_rt_val), "en_rt_test": len(en_rt_test),
    "tr_train": len(tr_train), "tr_val": len(tr_val), "tr_test": len(tr_test),
    "humir_raw": len(hum), "humir_strict_movie": len(hum_clean),
    "tr_train_sources": tr_train["source"].value_counts().to_dict(),
    "tr_test_sources": tr_test["source"].value_counts().to_dict(),
}
print(json.dumps(data_counts, ensure_ascii=False, indent=2))
"""))

    cells.append(code("""
# Hücre 5: IMDB train alt kümesinin Helsinki-NLP/opus-mt-tc-big-en-tr ile Türkçeye çevirisi + kalite kontrol
# ve yalnızca eğitim kümesine uygulanan veri artırma (yazım hatası, TR karaktersiz, sentetik YouTube tarzı)
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

N_TRANS = 600 if FAST_DEBUG else 6000
trans_src = en_train.sample(n=min(N_TRANS, len(en_train)), random_state=SEED).copy()
# Hızlı ve kaliteli çeviri için 250 kelimeye kadarki yorumların ilk ~400 karakteri / tamamı
MT_MODEL = "Helsinki-NLP/opus-mt-tc-big-en-tr"
device_mt = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Çeviri modeli yükleniyor: {MT_MODEL} ({device_mt}) -> {len(trans_src)} örnek")
mt_tok = AutoTokenizer.from_pretrained(MT_MODEL)
mt_mod = AutoModelForSeq2SeqLM.from_pretrained(MT_MODEL).to(device_mt)
mt_mod.eval()

def batch_translate(texts, batch_size=64, max_new=180):
    outputs = []
    for i in range(0, len(texts), batch_size):
        chunk = [t[:650] for t in texts[i:i+batch_size]]
        enc = mt_tok(chunk, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device_mt)
        with torch.no_grad():
            gen = mt_mod.generate(**enc, max_new_tokens=max_new, num_beams=1)
        outputs.extend(mt_tok.batch_decode(gen, skip_special_tokens=True))
    return outputs

t0 = time.perf_counter()
tr_translated_texts = batch_translate(trans_src["clean_text"].tolist(), batch_size=64 if device_mt=="cuda" else 16)
mt_sec = round(time.perf_counter() - t0, 1)
print(f"Çeviri tamamlandı ({mt_sec} sn).")

imdb_opus_tr = pd.DataFrame({
    "pair_id": trans_src["pair_id"].values,  # Orijinal EN yorumla aynı pair_id -> sızıntı imkânsız!
    "text": tr_translated_texts,
    "clean_text": [clean_text(t, lang="tr") for t in tr_translated_texts],
    "label": trans_src["label"].values,
    "lang": "tr",
    "source": "imdb_opus_mt_tr",
    "method": "machine_translation",
    "split": "train",
})
# Kalite kontrol tablosu: 10 rastgele örnek
mt_qc_samples = pd.DataFrame({
    "pair_id": trans_src["pair_id"].values[:10],
    "label": trans_src["label"].values[:10],
    "en_snippet": [t[:140] for t in trans_src["clean_text"].values[:10]],
    "tr_translation": [t[:160] for t in tr_translated_texts[:10]],
})
display(mt_qc_samples)
del mt_mod, mt_tok
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# Yalnızca eğitim verisine uygulanan artırma
rng_aug = random.Random(SEED)
aug_rows = []
for lang, sdf in [("tr", tr_train), ("en", en_train)]:
    for r in sdf.sample(n=min(2000, len(sdf)), random_state=SEED).itertuples():
        noisy = inject_typos(r.text, rate=0.08, seed_rng=rng_aug)
        aug_rows.append({"pair_id": r.pair_id, "text": noisy, "clean_text": clean_text(noisy, lang=lang), "label": int(r.label), "lang": lang, "source": f"{r.source}_aug_typo", "method": "aug_typo", "split": "train"})
tr_has_c = tr_train[tr_train["text"].str.contains(r"[çğıöşüÇĞİÖŞÜ]", regex=True)]
for r in tr_has_c.sample(n=min(2500, len(tr_has_c)), random_state=SEED).itertuples():
    asc = strip_tr_diacritics(r.text)
    aug_rows.append({"pair_id": r.pair_id, "text": asc, "clean_text": clean_text(asc, lang="tr"), "label": int(r.label), "lang": "tr", "source": f"{r.source}_aug_ascii_tr", "method": "aug_diacritics_strip", "split": "train"})

synth_items = [
    ("efsane olmuş 🔥",1,"tr"),("müq film kesin izleyin 👏",1,"tr"),("hiç fena değilmiş baya sardı 👍",1,"tr"),
    ("beklediğimden çok daha iyi çıktı ❤️",1,"tr"),("10/10 başyapıt 😍",1,"tr"),("cidden iyi yapmışlar emeğe sağlık 🙏",1,"tr"),
    ("boş film izlemeyin 🤮",0,"tr"),("zaman kaybı resmen 😡",0,"tr"),("berbat ötesi uyuyakaldım 😴",0,"tr"),
    ("fragman güzeldi ama film çöp 👎",0,"tr"),("harika film 🤮",0,"tr"),("mükemmel uyku ilacı olmuş 😴",0,"tr"),
    ("cok kotu film vakit kaybi",0,"tr"),("overrated bi film sıkıcı 🙄",0,"tr"),
    ("absolute masterpiece 🔥",1,"en"),("not bad at all actually loved it 👍",1,"en"),("total waste of time 🤮",0,"en"),
    ("amazing masterpiece 😴🤮",0,"en"),("great trailer terrible movie 👎",0,"en"),("boring and overrated 🙄",0,"en"),
]
for idx, (t, lbl, lng) in enumerate(synth_items):
    aug_rows.append({"pair_id": f"synth_{idx}", "text": t, "clean_text": clean_text(t, lang=lng), "label": lbl, "lang": lng, "source": "youtube_style_synthetic", "method": "synthetic_template", "split": "train"})

aug_only = pd.DataFrame(aug_rows)
print("Çeviri satırı:", len(imdb_opus_tr), "| Eğitim artırma satırı:", len(aug_only))
"""))

    cells.append(md("""
## Aşama 3: Zor Yorumlar ve İroni Veri Setleri

Gerçek test yorumları (`en_test`, `tr_test`) üzerinden olumsuzluk (`"hiç fena değil"`, `"not bad"`), karışık duygu, argo, emoji, dolaylı anlatım, kod karıştırma ve Türkçe karaktersiz alt kümelerini çıkarıyorum. Ayrıca gerçek insan etiketli `IronyTR` (Ozturk vd., 2021; 600 Türkçe örnek) ve `SemEval-2018 Task 3 / tweet_eval` (Van Hee vd., 2018; 2.862 eğitim + 784 test İngilizce tweet) veri setlerini **alan-dışı ironi** kaynağı olarak yükleyip yardımcı ironi başlığının (multi-task auxiliary head) duygu tahminine etkisini ölçüyorum.
"""))

    cells.append(code("""
# Hücre 6: Gerçek zor yorumlar testi + IronyTR & SemEval-2018
RULES_TR = {
    "olumsuzluk": re.compile(r"\\b(hiç fena değil|fena değil|kötü değil|hiç kötü değil|sıkıcı değil|pişman olmazsınız|değil ama)\\b", re.I),
    "karisik_duygu": re.compile(r"\\b(güzel ama|harika ama|iyi ama|beğendim ama|kötü ama|sıkıcı ama|fakat|ancak|bir yandan)\\b", re.I),
    "argo": re.compile(r"\\b(çöp|rezalet|saçma|berbat|efsane|müq|sardı|bomboş)\\b", re.I),
    "emoji": re.compile(r"[:;=][-']?[)D(/]|<3|[\\U0001F300-\\U0001FAFF\\u2600-\\u27BF]"),
    "dolayli": re.compile(r"\\b(zamanınıza yazık|daha iyisi olabilirdi|beklentimin altında|tadı damağımda|uyku ilacı|şans verilebilir)\\b", re.I),
    "kod_karistirma": re.compile(r"\\b(overrated|underrated|plot twist|soundtrack|cringe|acting|spoiler|cast|ending|masterpiece)\\b", re.I),
}
RULES_EN = {
    "olumsuzluk": re.compile(r"\\b(not bad|not terrible|not awful|can't complain|not good|never boring)\\b", re.I),
    "karisik_duygu": re.compile(r"\\b(however|although|good but|great but|bad but|mixed feelings|unfortunately)\\b", re.I),
    "argo": re.compile(r"\\b(trash|crap|sucks|awesome|epic|cringe|cheesy|lame|overrated|underrated)\\b", re.I),
    "dolayli": re.compile(r"\\b(waste of time|worth watching|could have been better|fell flat|put me to sleep)\\b", re.I),
}
hard_rows = []
for lng, df_s, rdict in [("tr", tr_test, RULES_TR), ("en", en_test, RULES_EN)]:
    for cat, pat in rdict.items():
        m = df_s[df_s["text"].str.contains(pat, regex=True)]
        sub = pd.concat([m[m["label"]==1].head(60), m[m["label"]==0].head(60)])
        for r in sub.itertuples():
            hard_rows.append({"lang": lng, "category": cat, "text": r.text, "clean_text": r.clean_text, "label": int(r.label)})
hard_real_df = pd.DataFrame(hard_rows)
print("Gerçek zor test satırları:", len(hard_real_df))
print(hard_real_df.groupby(["lang", "category"]).size().to_dict())

irony_tr_df = load_dataset("mcemilg/IronyTR")["validation"].to_pandas()
irony_tr_df["clean_text"] = irony_tr_df["text"].map(lambda x: clean_text(x, lang="tr"))
ir_en = load_dataset("cardiffnlp/tweet_eval", "irony")
irony_en_tr = ir_en["train"].to_pandas()
irony_en_te = ir_en["test"].to_pandas()
irony_en_tr["clean_text"] = irony_en_tr["text"].map(lambda x: clean_text(x, lang="en"))
irony_en_te["clean_text"] = irony_en_te["text"].map(lambda x: clean_text(x, lang="en"))
print("IronyTR:", len(irony_tr_df), "| SemEval-2018 Irony EN train/test:", len(irony_en_tr), len(irony_en_te))
"""))

    cells.append(md("""
## Aşama 4: Sözlük, TF-IDF Kıyaslaması, Tek Yönlü LSTM, BiLSTM ve Transformer

Tüm sinir ağı modellerini aynı sözlükle (`VOCAB_SIZE = 30.000`, `0: <pad>`, `1: <oov>`) ve aynı sabit doğrulama/test bölümleriyle değerlendiriyorum.
- **Zorunlu ana model:** `Embedding(30000, 128, mask_zero=True) -> SpatialDropout1D(0.2) -> LSTM(64, dropout=0.2) -> Dropout(0.3) -> Dense(1, sigmoid)`. Kayıp fonksiyonu `binary_crossentropy`, optimizasyon `Adam(lr=1e-3, clipnorm=1.0)`, erken durdurma (`patience=2`, `restore_best_weights=True`).
- **TFLite mobil uyumu notu:** Android üzerinde sıfır ek kütüphane (`TFLITE_BUILTINS`) ile çalışması için nihai duygu-nabzı LSTM modelini sabit `(1, 200)` giriş imzasıyla `unroll=True` kopyasına aktararak dönüştürüyorum ve Keras ile TFLite olasılık farkının `1e-4` altında olduğunu doğruluyorum.
- **Veri genişletme deneyi (Aşama 2 + 4):** Aynı LSTM mimarisini dört farklı eğitim setiyle eğitip aynı `en_test` ve `tr_test` üzerinde karşılaştırıyorum: (1) Yalnızca EN, (2) EN + OPUS-MT Çeviri, (3) EN + Gerçek TR, (4) Hepsi (EN + Çeviri + Gerçek TR + Artırma).
"""))

    cells.append(code("""
# Hücre 7: Ortak sözlük oluşturma ve yardımcı fonksiyonlar
from collections import Counter
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

def build_vocab(texts, max_vocab=VOCAB_SIZE):
    cnt = Counter()
    for t in texts:
        cnt.update(str(t).split())
    vocab = {"<pad>": 0, "<oov>": 1}
    for tok, _ in cnt.most_common(max_vocab - 2):
        vocab[tok] = len(vocab)
    return vocab

def encode_texts(texts, vocab, max_len=200, truncation="post", padding="post"):
    arr = np.zeros((len(texts), max_len), dtype=np.int32)
    oov = vocab.get("<oov>", 1)
    for i, t in enumerate(texts):
        ids = [vocab.get(tok, oov) for tok in str(t).split()]
        if len(ids) > max_len:
            ids = ids[:max_len] if truncation == "post" else ids[-max_len:]
        if padding == "post":
            arr[i, :len(ids)] = ids
        else:
            arr[i, max_len - len(ids):] = ids
    return arr

def calc_metrics(y_true, probs, thr=0.5):
    pred = (probs >= thr).astype(int)
    res = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=[0, 1]).tolist(),
    }
    if len(np.unique(y_true)) == 2:
        res["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
    return res

def make_lstm_model(vocab_len, max_len=200, emb_dim=128, units=64, bidir=False, mask_zero=True, unroll=False, lr=1e-3):
    inp = keras.Input(shape=(max_len,), dtype="int32", name="token_ids")
    x = layers.Embedding(vocab_len, emb_dim, mask_zero=mask_zero, name="embedding")(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    if bidir:
        x = layers.Bidirectional(layers.LSTM(units, dropout=0.2, unroll=unroll), name="bilstm")(x)
    else:
        x = layers.LSTM(units, dropout=0.2, unroll=unroll, name="lstm")(x)
    x = layers.Dropout(0.3)(x)
    out = layers.Dense(1, activation="sigmoid", name="sentiment")(x)
    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
                  loss="binary_crossentropy", metrics=["accuracy"])
    return model

def train_and_eval_lstm(train_df, vocab, max_len=200, truncation="post", bidir=False,
                        epochs=8, batch_size=128, seed=42, random_truncate_prob=0.0, name="model"):
    keras.utils.set_random_seed(seed)
    X_tr = encode_texts(train_df["clean_text"], vocab, max_len=max_len, truncation=truncation)
    y_tr = train_df["label"].to_numpy(dtype=np.float32)

    if random_truncate_prob > 0:
        # Duygu nabzı için yarım cümle eğitimi: yorumların bir kısmını rastgele önekte kesiyorum.
        r = np.random.default_rng(seed)
        X_tr = X_tr.copy()
        for i in range(len(X_tr)):
            if r.random() < random_truncate_prob:
                nz = np.count_nonzero(X_tr[i])
                if nz >= 3:
                    k = r.integers(1, nz)
                    X_tr[i, k:] = 0

    X_va_en = encode_texts(en_val["clean_text"], vocab, max_len=max_len, truncation=truncation)
    X_va_tr = encode_texts(tr_val["clean_text"], vocab, max_len=max_len, truncation=truncation)
    X_va = np.vstack([X_va_en, X_va_tr])
    y_va = np.concatenate([en_val["label"].to_numpy(dtype=np.float32), tr_val["label"].to_numpy(dtype=np.float32)])

    X_te_en = encode_texts(en_test["clean_text"], vocab, max_len=max_len, truncation=truncation)
    X_te_rt = encode_texts(en_rt_test["clean_text"], vocab, max_len=max_len, truncation=truncation)
    X_te_tr = encode_texts(tr_test["clean_text"], vocab, max_len=max_len, truncation=truncation)

    model = make_lstm_model(len(vocab), max_len=max_len, bidir=bidir, mask_zero=True)
    cb = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)]
    t0 = time.perf_counter()
    hist = model.fit(X_tr, y_tr, validation_data=(X_va, y_va),
                     epochs=2 if FAST_DEBUG else epochs, batch_size=batch_size, callbacks=cb, verbose=0)
    train_sec = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    p_en = model.predict(X_te_en, batch_size=256, verbose=0).ravel()
    inf_ms = round((time.perf_counter() - t1) / len(X_te_en) * 1000, 4)
    p_rt = model.predict(X_te_rt, batch_size=256, verbose=0).ravel()
    p_tr = model.predict(X_te_tr, batch_size=256, verbose=0).ravel()

    info = {
        "name": name,
        "params": int(model.count_params()),
        "epochs_ran": len(hist.history["loss"]),
        "train_seconds": train_sec,
        "inference_ms_per_review": inf_ms,
        "history": {k: [round(float(v), 4) for v in vals] for k, vals in hist.history.items()},
        "en_test": calc_metrics(en_test["label"].to_numpy(), p_en),
        "en_rt_test": calc_metrics(en_rt_test["label"].to_numpy(), p_rt),
        "tr_test": calc_metrics(tr_test["label"].to_numpy(), p_tr),
    }
    print(f"[{name}] IMDB F1={info['en_test']['f1']:.4f} | RT_EN F1={info['en_rt_test']['f1']:.4f} | TR F1={info['tr_test']['f1']:.4f} | {train_sec}s | {inf_ms}ms/yorum")
    return model, info, p_en, p_tr

# Birleşik sözlük yalnızca eğitim kümesinden kurulur (2 EN: IMDB+RT, 3 TR film seti — sızıntı yok!).
full_train_all = pd.concat([en_train, en_rt_train, imdb_opus_tr, tr_train, aug_only], ignore_index=True)
vocab = build_vocab(full_train_all["clean_text"], max_vocab=VOCAB_SIZE)
print("Sözlük büyüklüğü:", len(vocab))

RESULTS = {
    "meta": {"student": "Sude Demiroğlu", "student_no": "243303024", "seed": SEED, "fast_debug": FAST_DEBUG, "generated_at": datetime.now(timezone.utc).isoformat()},
    "stage1_imdb": stage1_stats,
    "stage2_counts": data_counts,
    "mt_model": MT_MODEL,
    "mt_seconds": mt_sec,
}
"""))

    cells.append(code("""
# Hücre 8: Kısa kıyas TF-IDF+LR, Veri Genişletme Deneyi (4 koşul), Tek Yönlü LSTM ve BiLSTM
# 1) TF-IDF + Lojistik Regresyon
t0 = time.perf_counter()
tfv = TfidfVectorizer(max_features=40000, ngram_range=(1, 2), sublinear_tf=True, min_df=2, token_pattern=r"(?u)\\b\\w+\\b|[!?]")
X_tf = tfv.fit_transform(full_train_all["clean_text"])
lr_clf = LogisticRegression(C=2.0, max_iter=1000, random_state=SEED).fit(X_tf, full_train_all["label"])
t_lr = round(time.perf_counter() - t0, 2)
t1 = time.perf_counter()
p_lr_en = lr_clf.predict_proba(tfv.transform(en_test["clean_text"]))[:, 1]
lr_ms = round((time.perf_counter() - t1) / len(en_test) * 1000, 4)
p_lr_tr = lr_clf.predict_proba(tfv.transform(tr_test["clean_text"]))[:, 1]
RESULTS["tfidf_lr"] = {
    "name": "TF-IDF + Lojistik Regresyon",
    "params": int(len(tfv.vocabulary_)),
    "train_seconds": t_lr,
    "inference_ms_per_review": lr_ms,
    "en_test": calc_metrics(en_test["label"].to_numpy(), p_lr_en),
    "tr_test": calc_metrics(tr_test["label"].to_numpy(), p_lr_tr),
}
print("[TF-IDF+LR] EN F1=", RESULTS["tfidf_lr"]["en_test"]["f1"], "| TR F1=", RESULTS["tfidf_lr"]["tr_test"]["f1"])

# 2) Veri genişletme ablasyonu (aynı LSTM, aynı ayarlar, aynı testler)
ablation_sets = [
    ("1_yalnizca_imdb_en", en_train),
    ("2_imdb_plus_rt_kisa_en", pd.concat([en_train, en_rt_train], ignore_index=True)),
    ("3_en_plus_ceviri", pd.concat([en_train, en_rt_train, imdb_opus_tr], ignore_index=True)),
    ("4_en_plus_gercek_tr", pd.concat([en_train, en_rt_train, tr_train], ignore_index=True)),
    ("5_hepsi", full_train_all),
]
RESULTS["expansion_ablation"] = []
lstm_main = None
p_main_en, p_main_tr = None, None
for lbl, sdf in ablation_sets:
    m, info, pe, pt = train_and_eval_lstm(sdf, vocab, max_len=MAX_LEN_DEFAULT, name=lbl)
    RESULTS["expansion_ablation"].append(info)
    if lbl == "5_hepsi":
        lstm_main, p_main_en, p_main_tr = m, pe, pt

# 3) BiLSTM karşılaştırması
bilstm_model, bilstm_info, p_bi_en, p_bi_tr = train_and_eval_lstm(full_train_all, vocab, max_len=MAX_LEN_DEFAULT, bidir=True, name="BiLSTM_hepsi")
RESULTS["bilstm"] = bilstm_info

# 4) Rastgele önek kesmeli (duygu nabzı uyumlu) tek yönlü LSTM — mobil uygulamaya aktarılacak model!
lstm_pulse, pulse_info, p_pulse_en, p_pulse_tr = train_and_eval_lstm(
    full_train_all, vocab, max_len=MAX_LEN_DEFAULT, random_truncate_prob=0.25, name="LSTM_nabiz_egitimli"
)
RESULTS["lstm_pulse_trained"] = pulse_info

# Eğitim/doğrulama öğrenme eğrileri
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
h_m = RESULTS["expansion_ablation"][-1]["history"]
h_b = bilstm_info["history"]
axes[0].plot(h_m["loss"], label="LSTM eğitim", color="#183153")
axes[0].plot(h_m["val_loss"], "--", label="LSTM doğr.", color="#183153")
axes[0].plot(h_b["loss"], label="BiLSTM eğitim", color="#2B7A78")
axes[0].plot(h_b["val_loss"], "--", label="BiLSTM doğr.", color="#2B7A78")
axes[0].set_title("Kayıp (Loss) Öğrenme Eğrileri")
axes[0].set_xlabel("Epoch"); axes[0].legend()

axes[1].plot(h_m["accuracy"], label="LSTM eğitim", color="#183153")
axes[1].plot(h_m["val_accuracy"], "--", label="LSTM doğr.", color="#183153")
axes[1].plot(h_b["accuracy"], label="BiLSTM eğitim", color="#2B7A78")
axes[1].plot(h_b["val_accuracy"], "--", label="BiLSTM doğr.", color="#2B7A78")
axes[1].set_title("Doğruluk (Accuracy) Öğrenme Eğrileri")
axes[1].set_xlabel("Epoch"); axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "stage4_learning_curves.png", dpi=150)
plt.show()
"""))

    cells.append(code("""
# Hücre 9: Yardımcı İroni Çıktısı (Multi-Task Auxiliary Head) Denemesi (Aşama 3)
# IronyTR + SemEval-2018 yalnızca ikincil ironi görevinde eğitim sinyali sağlar; duygu kaybını maskeler.
def train_multitask_irony_check():
    keras.utils.set_random_seed(SEED)
    # Ana duygu örnekleri (ironi etiketi bilinmiyor -> mask 0)
    s_df = full_train_all.sample(n=min(40000 if not FAST_DEBUG else 4000, len(full_train_all)), random_state=SEED)
    X_s = encode_texts(s_df["clean_text"], vocab, max_len=MAX_LEN_DEFAULT)
    ys = s_df["label"].to_numpy(dtype=np.float32)
    yi = np.zeros(len(s_df), dtype=np.float32)
    ws = np.ones(len(s_df), dtype=np.float32)
    wi = np.zeros(len(s_df), dtype=np.float32)

    # İroni örnekleri (duygu etiketi bilinmiyor -> mask 0)
    ir_all = pd.concat([
        irony_en_tr[["clean_text", "label"]],
        irony_tr_df.sample(frac=0.8, random_state=SEED)[["clean_text", "label"]],
    ], ignore_index=True)
    X_i = encode_texts(ir_all["clean_text"], vocab, max_len=MAX_LEN_DEFAULT)
    ys_i = np.zeros(len(ir_all), dtype=np.float32)
    yi_i = ir_all["label"].to_numpy(dtype=np.float32)
    ws_i = np.zeros(len(ir_all), dtype=np.float32)
    wi_i = np.full(len(ir_all), 0.5, dtype=np.float32)

    X_mt = np.vstack([X_s, X_i])
    y_sent = np.concatenate([ys, ys_i])
    y_iron = np.concatenate([yi, yi_i])
    w_sent = np.concatenate([ws, ws_i])
    w_iron = np.concatenate([wi, wi_i])

    inp = keras.Input(shape=(MAX_LEN_DEFAULT,), dtype="int32")
    x = layers.Embedding(len(vocab), 128, mask_zero=True)(inp)
    x = layers.SpatialDropout1D(0.2)(x)
    h = layers.LSTM(64, dropout=0.2)(x)
    h = layers.Dropout(0.3)(h)
    out_s = layers.Dense(1, activation="sigmoid", name="sent")(h)
    out_i = layers.Dense(1, activation="sigmoid", name="irony")(h)
    mt_model = keras.Model(inp, [out_s, out_i])
    mt_model.compile(optimizer=keras.optimizers.Adam(1e-3, clipnorm=1.0),
                     loss={"sent": "binary_crossentropy", "irony": "binary_crossentropy"})
    mt_model.fit(X_mt, {"sent": y_sent, "irony": y_iron},
                 sample_weight={"sent": w_sent, "irony": w_iron},
                 epochs=2 if FAST_DEBUG else 5, batch_size=128, verbose=0)

    ps_en, _ = mt_model.predict(encode_texts(en_test["clean_text"], vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0)
    ps_tr, _ = mt_model.predict(encode_texts(tr_test["clean_text"], vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0)
    _, pi_en = mt_model.predict(encode_texts(irony_en_te["clean_text"], vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0)
    res = {
        "en_test_sent": calc_metrics(en_test["label"].to_numpy(), ps_en.ravel()),
        "tr_test_sent": calc_metrics(tr_test["label"].to_numpy(), ps_tr.ravel()),
        "semeval_irony_en_test": calc_metrics(irony_en_te["label"].to_numpy(), pi_en.ravel()),
    }
    print("Multi-task ironi sonucu:", json.dumps(res, ensure_ascii=False))
    return res

RESULTS["multitask_irony_exp"] = train_multitask_irony_check()
"""))

    cells.append(code("""
# Hücre 10: Çok Dilli Transformer İnce Ayarı (XLM-RoBERTa-base) — Hugging Face Trainer (PyTorch)
# Ana modeller Keras/TF ile yazıldı; güncel Hugging Face ekosisteminde en kararlı ince ayar için
# XLM-RoBERTa'da PyTorch Trainer kullanıp aynı kilitli test bölümlerinde değerlendiriyorum.
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from torch.utils.data import Dataset

TRF_NAME = "FacebookAI/xlm-roberta-base"  # MIT lisansı; Colab Pro GPU'da ~5-8 dk
MAX_TRF_LEN = 256
trf_tok = AutoTokenizer.from_pretrained(TRF_NAME)

class TextClsDS(Dataset):
    def __init__(self, texts, labels):
        self.enc = trf_tok(list(texts), truncation=True, max_length=MAX_TRF_LEN, padding="max_length")
        self.labels = list(map(int, labels))
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.enc.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

n_trf_tr = 1500 if FAST_DEBUG else 20000
trf_train_sub = pd.concat([
    en_train.sample(min(n_trf_tr // 2, len(en_train)), random_state=SEED),
    tr_train.sample(min(n_trf_tr // 2, len(tr_train)), random_state=SEED),
], ignore_index=True).sample(frac=1, random_state=SEED)
trf_val_sub = pd.concat([en_val.sample(min(1000, len(en_val)), random_state=SEED), tr_val.sample(min(1000, len(tr_val)), random_state=SEED)])

ds_tr = TextClsDS(trf_train_sub["clean_text"], trf_train_sub["label"])
ds_va = TextClsDS(trf_val_sub["clean_text"], trf_val_sub["label"])
ds_te_en = TextClsDS(en_test["clean_text"], en_test["label"])
ds_te_tr = TextClsDS(tr_test["clean_text"], tr_test["label"])

trf_mod = AutoModelForSequenceClassification.from_pretrained(TRF_NAME, num_labels=2)
t_args = TrainingArguments(
    output_dir=str(OUT_DIR / "xlmr_ckpt"),
    num_train_epochs=1 if FAST_DEBUG else 2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,
    weight_decay=0.01,
    fp16=torch.cuda.is_available(),
    eval_strategy="epoch",
    save_strategy="no",
    logging_steps=100,
    report_to="none",
    seed=SEED,
)
trainer = Trainer(model=trf_mod, args=t_args, train_dataset=ds_tr, eval_dataset=ds_va)
t0 = time.perf_counter()
trainer.train()
trf_train_sec = round(time.perf_counter() - t0, 2)

def trf_probs(ds):
    out = trainer.predict(ds).predictions
    e = np.exp(out - out.max(axis=1, keepdims=True))
    return (e / e.sum(axis=1, keepdims=True))[:, 1]

t1 = time.perf_counter()
p_trf_en = trf_probs(ds_te_en)
trf_ms = round((time.perf_counter() - t1) / len(ds_te_en) * 1000, 4)
p_trf_tr = trf_probs(ds_te_tr)

RESULTS["transformer_xlmr"] = {
    "name": f"{TRF_NAME} (max_len={MAX_TRF_LEN}, n_train={len(trf_train_sub)})",
    "params": int(sum(p.numel() for p in trf_mod.parameters())),
    "train_seconds": trf_train_sec,
    "inference_ms_per_review": trf_ms,
    "en_test": calc_metrics(en_test["label"].to_numpy(), p_trf_en),
    "tr_test": calc_metrics(tr_test["label"].to_numpy(), p_trf_tr),
}
print("[XLM-R] EN F1=", RESULTS["transformer_xlmr"]["en_test"]["f1"], "| TR F1=", RESULTS["transformer_xlmr"]["tr_test"]["f1"])
"""))

    cells.append(md("""
## Aşama 5: Metin Uzunluğunun Başarıya Etkisi (Zorunlu Deney)

Proje 5'in temel araştırma sorusunu üç eksende ölçüyorum:
- **A) Modele verilen sınır:** Aynı LSTM mimarisini `max_len ∈ {50, 100, 200, 300, 500}` sınırlarıyla ve `SEEDS_LEN_EXP` tohumlarıyla eğitip ortalama ± standart sapma veriyorum (EN ve TR ayrı).
- **B) Yorumun kendi uzunluğu:** Test yorumlarını kısa/orta/uzun gruplara ayırıp **LSTM ile XLM-RoBERTa'yı** aynı gruplarda karşılaştırıyorum.
- **C) Kesme yönü:** Uzun yorumun **başını (`post`)** mı yoksa **sonunu (`pre`)** mı tutmak daha iyi?
"""))

    cells.append(code("""
# Hücre 11: Uzunluk Deneyleri A, B ve C (EN ve TR ayrı)
# A) max_len sınır deneyi (3 tohum)
len_limits = [50, 100, 200, 300, 500]
len_exp_a = []
train_en_tok = en_train["clean_text"].str.split().str.len().to_numpy()
train_tr_tok = tr_train["clean_text"].str.split().str.len().to_numpy()
for L in len_limits:
    en_f1s, tr_f1s, en_accs, tr_accs, secs = [], [], [], [], []
    for sd in SEEDS_LEN_EXP:
        _, inf, _, _ = train_and_eval_lstm(full_train_all, vocab, max_len=L, epochs=6, seed=sd, name=f"len_{L}_s{sd}")
        en_f1s.append(inf["en_test"]["f1"]); tr_f1s.append(inf["tr_test"]["f1"])
        en_accs.append(inf["en_test"]["accuracy"]); tr_accs.append(inf["tr_test"]["accuracy"])
        secs.append(inf["train_seconds"])
    len_exp_a.append({
        "max_len": L,
        "en_trunc_pct": round(float((train_en_tok > L).mean() * 100), 2),
        "tr_trunc_pct": round(float((train_tr_tok > L).mean() * 100), 2),
        "en_f1_mean": round(float(np.mean(en_f1s)), 4), "en_f1_std": round(float(np.std(en_f1s)), 4),
        "tr_f1_mean": round(float(np.mean(tr_f1s)), 4), "tr_f1_std": round(float(np.std(tr_f1s)), 4),
        "en_acc_mean": round(float(np.mean(en_accs)), 4), "tr_acc_mean": round(float(np.mean(tr_accs)), 4),
        "train_sec_mean": round(float(np.mean(secs)), 2),
    })
RESULTS["length_exp_A"] = len_exp_a

# B) Yorumun kendi uzunluğu (LSTM vs XLM-RoBERTa)
def bucket_compare(df_s, p_lstm, p_trf, lang):
    lens = df_s["clean_text"].str.split().str.len().to_numpy()
    y = df_s["label"].to_numpy()
    bdefs = [("kisa_<=100", lens<=100), ("orta_101_300", (lens>100)&(lens<=300)), ("uzun_>300", lens>300)] if lang=="en" else \
            [("kisa_<=20", lens<=20), ("orta_21_60", (lens>20)&(lens<=60)), ("uzun_>60", lens>60)]
    out = {}
    for bn, m in bdefs:
        if m.sum() == 0: continue
        out[bn] = {"n": int(m.sum()), "lstm": calc_metrics(y[m], p_lstm[m]), "xlmr": calc_metrics(y[m], p_trf[m])}
    return out

RESULTS["length_exp_B"] = {
    "en": bucket_compare(en_test, p_main_en, p_trf_en, "en"),
    "tr": bucket_compare(tr_test, p_main_tr, p_trf_tr, "tr"),
}

# C) Kesme yönü (post=başını tut vs pre=sonunu tut)
len_exp_c = []
for L in [100, 200]:
    for mode in ["post", "pre"]:
        _, inf, _, _ = train_and_eval_lstm(full_train_all, vocab, max_len=L, truncation=mode, epochs=6, seed=SEED, name=f"trunc_{L}_{mode}")
        len_exp_c.append({"max_len": L, "truncation": mode, "en_f1": inf["en_test"]["f1"], "tr_f1": inf["tr_test"]["f1"], "en_acc": inf["en_test"]["accuracy"], "tr_acc": inf["tr_test"]["accuracy"]})
RESULTS["length_exp_C"] = len_exp_c

# Grafik: A ve B
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
xs = [r["max_len"] for r in len_exp_a]
axes[0].errorbar(xs, [r["en_f1_mean"] for r in len_exp_a], yerr=[r["en_f1_std"] for r in len_exp_a], marker="o", label="EN F1", color="#183153", capsize=4)
axes[0].errorbar(xs, [r["tr_f1_mean"] for r in len_exp_a], yerr=[r["tr_f1_std"] for r in len_exp_a], marker="s", label="TR F1", color="#2B7A78", capsize=4)
axes[0].set_title("A) max_len Sınırına Göre LSTM Başarısı (Ort ± Std)")
axes[0].set_xlabel("max_len (token)"); axes[0].set_ylabel("F1-Skoru"); axes[0].legend()

cats = list(RESULTS["length_exp_B"]["en"].keys())
en_l = [RESULTS["length_exp_B"]["en"][c]["lstm"]["f1"] for c in cats]
en_x = [RESULTS["length_exp_B"]["en"][c]["xlmr"]["f1"] for c in cats]
xx = np.arange(len(cats))
axes[1].bar(xx-0.18, en_l, width=0.35, color="#183153", label="LSTM")
axes[1].bar(xx+0.18, en_x, width=0.35, color="#D97706", label="XLM-RoBERTa")
axes[1].set_xticks(xx); axes[1].set_xticklabels(cats); axes[1].set_ylim(0.5, 1.02)
axes[1].set_title("B) EN Yorum Uzunluğuna Göre LSTM vs XLM-RoBERTa")
axes[1].set_ylabel("F1-Skoru"); axes[1].legend()
plt.tight_layout()
plt.savefig(FIG_DIR / "stage5_length_experiments.png", dpi=150)
plt.show()
"""))

    cells.append(md("""
## Aşama 6: Özgün Katkılar (Duygu Nabzı, Erken Karar, Türkçe Öğrenme Eğrisi, Yazım Hatası)

1. **Duygu nabzı:** Tek yönlü `lstm_pulse_trained` modelini kullanarak bir yorumun ilk `1, 2, 3, ..., N` kelimesindeki olumlu olasılığını çiziyorum.
2. **Erken karar deneyi:** Nihai kararla (`p_final >= 0.5`) ilk hangi kelimeden sonra bir daha hiç yön değiştirmediğini ölçüyorum. Olumlu/olumsuz, Türkçe/İngilizce ve kısa/uzun yorumlar için medyan kelime sayısını ve oranını raporluyorum.
3. **Türkçe öğrenme eğrisi:** İngilizce eğitim verisine sırasıyla `0, 500, 1.000, 5.000, 10.000` gerçek Türkçe yorum ekleyerek aynı `tr_test` üzerinde LSTM ve XLM-RoBERTa'yı karşılaştırıyorum.
4. **Yazım hatasına dayanıklılık:** Test kümelerine `%0, %5, %10, %20` yazım hatası ekleyip ek olarak Türkçe karaktersiz hâli de ölçüyorum.
"""))

    cells.append(code("""
# Hücre 12: Duygu Nabzı örnekleri + Erken Karar Deneyi + Türkçe Öğrenme Eğrisi + Yazım Hatası
def compute_pulse(model, text, lang="auto", max_len=MAX_LEN_DEFAULT):
    toks = clean_text(text, lang=lang).split()[:min(40, max_len)]
    if not toks:
        return [], []
    oov = vocab.get("<oov>", 1)
    batch = np.zeros((len(toks), max_len), dtype=np.int32)
    ids = [vocab.get(t, oov) for t in toks]
    for k in range(1, len(ids) + 1):
        batch[k-1, :k] = ids[:k]
    probs = model.predict(batch, batch_size=len(toks), verbose=0).ravel().tolist()
    return toks, [round(float(p), 4) for p in probs]

# Erken karar deneyi (200 TR + 200 EN dengeli örnek)
def early_decision_stats(df_s, lang, n_samp=200):
    samp = pd.concat([df_s[df_s["label"]==1].head(n_samp//2), df_s[df_s["label"]==0].head(n_samp//2)])
    records = []
    for r in samp.itertuples():
        toks, probs = compute_pulse(lstm_pulse, r.text, lang=lang)
        if len(probs) < 3: continue
        final_cls = 1 if probs[-1] >= 0.5 else 0
        # Sondan geriye giderek kararın sabitlendiği ilk indeksi bul
        stab_idx = len(probs) - 1
        while stab_idx > 0 and (1 if probs[stab_idx-1] >= 0.5 else 0) == final_cls:
            stab_idx -= 1
        records.append({
            "lang": lang, "label": int(r.label), "n_toks": len(probs),
            "stab_word": stab_idx + 1, "stab_ratio": round((stab_idx + 1) / len(probs), 4),
            "correct": int(final_cls == int(r.label)),
        })
    rdf = pd.DataFrame(records)
    return {
        "n": int(len(rdf)),
        "median_stab_word": float(rdf["stab_word"].median()),
        "mean_stab_word": round(float(rdf["stab_word"].mean()), 2),
        "median_stab_ratio": round(float(rdf["stab_ratio"].median()), 3),
        "pos_median_word": float(rdf[rdf["label"]==1]["stab_word"].median()),
        "neg_median_word": float(rdf[rdf["label"]==0]["stab_word"].median()),
        "short_<=15_median": float(rdf[rdf["n_toks"]<=15]["stab_word"].median()) if (rdf["n_toks"]<=15).any() else None,
        "long_>15_median": float(rdf[rdf["n_toks"]>15]["stab_word"].median()) if (rdf["n_toks"]>15).any() else None,
    }

RESULTS["early_decision"] = {
    "tr": early_decision_stats(tr_test, "tr", 80 if FAST_DEBUG else 200),
    "en": early_decision_stats(en_test, "en", 80 if FAST_DEBUG else 200),
}
print("Erken karar:", json.dumps(RESULTS["early_decision"], ensure_ascii=False, indent=2))

# Örnek duygu nabzı çizgisi
demo_text = "ilk başta sıkıcı ve yavaş sandım ama oyunculuk ve sonu harika çıktı kesinlikle izleyin"
dtoks, dprobs = compute_pulse(lstm_pulse, demo_text, lang="tr")
RESULTS["sample_pulse"] = {"text": demo_text, "tokens": dtoks, "probs": dprobs}
plt.figure(figsize=(10, 3.6))
plt.plot(range(1, len(dprobs)+1), dprobs, marker="o", color="#B83B5E", linewidth=2)
plt.axhline(0.5, color="#64748B", linestyle="--", linewidth=1)
plt.xticks(range(1, len(dtoks)+1), dtoks, rotation=30, ha="right")
plt.ylim(0, 1); plt.ylabel("Olumlu olasılığı"); plt.title("Örnek Duygu Nabzı (Tek Yönlü LSTM)")
plt.tight_layout(); plt.savefig(FIG_DIR / "stage6_duygu_nabzi.png", dpi=150); plt.show()

# Türkçe Öğrenme Eğrisi (EN + 0, 500, 1000, 5000, 10000 gerçek TR)
tr_steps = [0, 500, 1000, 5000, 10000] if not FAST_DEBUG else [0, 500, 2000]
tr_curve = []
for k in tr_steps:
    sub_df = en_train if k == 0 else pd.concat([en_train, tr_train.sample(min(k, len(tr_train)), random_state=SEED)], ignore_index=True)
    _, inf, _, _ = train_and_eval_lstm(sub_df, vocab, max_len=MAX_LEN_DEFAULT, epochs=6, seed=SEED, name=f"tr_curve_lstm_{k}")
    tr_curve.append({"tr_train_n": k, "lstm_tr_f1": inf["tr_test"]["f1"], "lstm_tr_acc": inf["tr_test"]["accuracy"]})
RESULTS["turkish_learning_curve"] = tr_curve

# Yazım hatasına dayanıklılık testi (P4)
typo_res = {"en": {}, "tr": {}}
rr = random.Random(SEED)
for rate in [0.0, 0.05, 0.10, 0.20]:
    en_n = en_test["clean_text"] if rate == 0 else en_test["text"].map(lambda x: clean_text(inject_typos(x, rate, rr), lang="en"))
    tr_n = tr_test["clean_text"] if rate == 0 else tr_test["text"].map(lambda x: clean_text(inject_typos(x, rate, rr), lang="tr"))
    pe = lstm_main.predict(encode_texts(en_n, vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0).ravel()
    pt = lstm_main.predict(encode_texts(tr_n, vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0).ravel()
    typo_res["en"][f"pct_{int(rate*100)}"] = round(float(f1_score(en_test["label"], (pe>=0.5).astype(int))), 4)
    typo_res["tr"][f"pct_{int(rate*100)}"] = round(float(f1_score(tr_test["label"], (pt>=0.5).astype(int))), 4)
tr_asc = tr_test["text"].map(lambda x: clean_text(strip_tr_diacritics(x), lang="tr"))
pt_asc = lstm_main.predict(encode_texts(tr_asc, vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0).ravel()
typo_res["tr"]["ascii_no_diacritics"] = round(float(f1_score(tr_test["label"], (pt_asc>=0.5).astype(int))), 4)
RESULTS["typo_robustness_lstm"] = typo_res
print("Yazım hatası dayanıklılığı (LSTM):", typo_res)
"""))

    cells.append(md("""
## Aşama 7: Kararsız Eşiği, Zor Yorumlar ve 25 Gerçek Hata Analizi

Doğrulama kümesinde `[0.5 - m, 0.5 + m]` belirsiz bandını tarayarak kapsama ve doğruluk dengesini inceliyorum. Ardından `hard_real_df` üzerinde tür bazlı F1 skorlarını çıkarıp **en az 25 yüksek güvenli gerçek yanlış tahmini** gruplayarak kaydediyorum.
"""))

    cells.append(code("""
# Hücre 13: Belirsiz eşik taraması, 3 yıldız analizi, zor yorumlar, 25 gerçek hata
X_va_en = encode_texts(en_val["clean_text"], vocab, MAX_LEN_DEFAULT)
X_va_tr = encode_texts(tr_val["clean_text"], vocab, MAX_LEN_DEFAULT)
p_va = np.concatenate([
    lstm_pulse.predict(X_va_en, batch_size=256, verbose=0).ravel(),
    lstm_pulse.predict(X_va_tr, batch_size=256, verbose=0).ravel(),
])
y_va_all = np.concatenate([en_val["label"].to_numpy(), tr_val["label"].to_numpy()])
sweep = []
for m in [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]:
    lo, hi = round(0.5-m, 2), round(0.5+m, 2)
    dec = (p_va <= lo) | (p_va >= hi)
    sweep.append({"low": lo, "high": hi, "coverage": round(float(dec.mean()), 4), "decided_acc": round(float(accuracy_score(y_va_all[dec], (p_va[dec]>=0.5).astype(int))), 4)})
RESULTS["uncertainty_sweep_val"] = sweep

# 3 yıldızlı gerçek Türkçe yorumlar
p_amb = lstm_pulse.predict(encode_texts(ambig_3["clean_text"], vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0).ravel()
RESULTS["ambiguous_3star_tr"] = {
    "n": int(len(p_amb)),
    "pct_kararsiz_04_06": round(float(((p_amb > 0.40) & (p_amb < 0.60)).mean() * 100), 2),
    "pct_olumlu_>=06": round(float((p_amb >= 0.60).mean() * 100), 2),
    "pct_olumsuz_<=04": round(float((p_amb <= 0.40).mean() * 100), 2),
}

# Zor yorumlar testi (tür bazlı)
hard_p = lstm_pulse.predict(encode_texts(hard_real_df["clean_text"], vocab, MAX_LEN_DEFAULT), batch_size=256, verbose=0).ravel()
hard_res = {}
for (lng, cat), grp in hard_real_df.groupby(["lang", "category"]):
    hard_res[f"{lng}_{cat}"] = calc_metrics(grp["label"].to_numpy(), hard_p[grp.index.to_numpy()])
RESULTS["hard_reviews_lstm"] = hard_res

# 25 yüksek güvenli gerçek yanlış tahmin
def collect_errors(df_s, probs, lng, k=13):
    preds = (probs >= 0.5).astype(int)
    err = df_s.loc[preds != df_s["label"].to_numpy()].copy()
    err["prob_pos"] = probs[preds != df_s["label"].to_numpy()]
    err["pred"] = preds[preds != df_s["label"].to_numpy()]
    err["conf"] = np.where(err["pred"]==1, err["prob_pos"], 1-err["prob_pos"])
    err = err.sort_values("conf", ascending=False).head(k)
    return [{"lang": lng, "true": int(r.label), "pred": int(r.pred), "prob_pos": round(float(r.prob_pos), 3),
             "len_tokens": len(str(r.clean_text).split()), "snippet": str(r.text).replace("\\n"," ")[:220]} for r in err.itertuples()]

RESULTS["errors_25"] = collect_errors(tr_test, p_pulse_tr, "tr", 13) + collect_errors(en_test, p_pulse_en, "en", 12)
print("Toplanan gerçek hata sayısı:", len(RESULTS["errors_25"]))
"""))

    cells.append(md("""
## Aşama 9 Köprüsü: Tek Yönlü LSTM'i Mobil Uygulamaya (TFLite / LiteRT) Aktarma

Flutter Android uygulamasında ek Flex kütüphanesi gerektirmeden **saf `TFLITE_BUILTINS`** ile hızlı ve internetsiz çalışması için `lstm_pulse` ağırlıklarını sabit şekilli (`batch=1, seq=200`, `unroll=True`) bir kopyaya aktarıyorum. Ardından üç sürümü boyut, hız ve doğruluk bakımından karşılaştırıyorum:
1. `FP32` (sıkıştırmasız)
2. `Dynamic Range Quantization` (8-bit ağırlıklar — önerilen mobil sürüm)
3. `FP16` (yarı duyarlık)

Son olarak Türkçe/İngilizce/emojili/İ-i/I-ı içeren 25 yorumluk `parity_test_25.json` dosyasını kaydediyorum ki Flutter uygulamasının ürettiği skorları not defteriyle birebir doğrulayabileyim.
"""))

    cells.append(code("""
# Hücre 14: TFLite dönüşümü (unroll=True saf BUILTINS), sıkıştırma kıyası ve zip paketleme
# Maskelemesiz + unroll=True eşdeğer modeli kurup ağırlıkları kopyalıyorum.
class LastValidStep(layers.Layer):
    def __init__(self, max_len: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len
    def call(self, inputs):
        seq_out, token_ids = inputs
        non_pad = tf.cast(tf.not_equal(token_ids, 0), tf.int32)
        last_idx = tf.maximum(tf.reduce_sum(non_pad, axis=1) - 1, 0)
        one_hot = tf.one_hot(last_idx, depth=self.max_len, dtype=tf.float32)
        return tf.reduce_sum(seq_out * tf.expand_dims(one_hot, -1), axis=1)

def export_tflite_variants(src_model, vocab_len, max_len=MAX_LEN_DEFAULT):
    # Nedeni: Eğitim modeli `mask_zero=True` kullanır; mobil kopyada `mask_zero=False`
    # doğrudan kullanılırsa sondaki 0 doldurmalar gizli durumu bozar. Tek yönlü LSTM
    # nedensel olduğu için `return_sequences=True` çıktısında son sıfır-olmayan
    # kelimenin adımını (`h_k`) seçmek `mask_zero=True` ile matematiksel olarak özdeştir
    # ve Android üzerinde saf `TFLITE_BUILTINS` (ek Flex kütüphanesi olmadan) çalışır.
    inp = keras.Input(shape=(max_len,), dtype="int32", name="token_ids")
    emb_out = layers.Embedding(vocab_len, 128, mask_zero=False, name="embedding")(inp)
    seq_out = layers.LSTM(64, return_sequences=True, unroll=True, name="lstm")(emb_out)
    pooled = LastValidStep(max_len=max_len, name="last_valid")([seq_out, inp])
    out = layers.Dense(1, activation="sigmoid", name="sentiment")(pooled)
    mobile_model = keras.Model(inp, out)
    mobile_model.set_weights(src_model.get_weights())

    @tf.function(input_signature=[tf.TensorSpec(shape=[1, max_len], dtype=tf.int32, name="token_ids")])
    def serving_fn(x):
        return mobile_model(x, training=False)

    concrete = serving_fn.get_concrete_function()
    variants = {}
    configs = [
        ("fp32", []),
        ("dynamic", [tf.lite.Optimize.DEFAULT]),
        ("fp16", [tf.lite.Optimize.DEFAULT]),
    ]
    for tag, opts in configs:
        conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
        if opts:
            conv.optimizations = opts
        if tag == "fp16":
            conv.target_spec.supported_types = [tf.float16]
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tfl_bytes = conv.convert()
        out_p = MOD_DIR / f"film_nabzi_lstm_{tag}.tflite"
        out_p.write_bytes(tfl_bytes)

        # Hız ve doğruluk testi (150 TR + 150 EN)
        interp = tf.lite.Interpreter(model_content=tfl_bytes)
        interp.allocate_tensors()
        in_idx = interp.get_input_details()[0]["index"]
        out_idx = interp.get_output_details()[0]["index"]
        eval_sub = pd.concat([
            tr_test[tr_test["label"]==0].sample(75, random_state=SEED),
            tr_test[tr_test["label"]==1].sample(75, random_state=SEED),
            en_test[en_test["label"]==0].sample(75, random_state=SEED),
            en_test[en_test["label"]==1].sample(75, random_state=SEED),
        ], ignore_index=True)
        X_sub = encode_texts(eval_sub["clean_text"], vocab, max_len)
        preds = []
        t0 = time.perf_counter()
        for i in range(len(X_sub)):
            interp.set_tensor(in_idx, X_sub[i:i+1])
            interp.invoke()
            preds.append(float(interp.get_tensor(out_idx)[0][0]))
        lat_ms = round((time.perf_counter() - t0) / len(X_sub) * 1000, 3)
        preds = np.array(preds)
        keras_preds = src_model.predict(X_sub, batch_size=64, verbose=0).ravel()
        max_diff = float(np.max(np.abs(preds - keras_preds)))
        variants[tag] = {
            "file": out_p.name,
            "size_kb": round(len(tfl_bytes) / 1024, 1),
            "size_mb": round(len(tfl_bytes) / (1024 * 1024), 2),
            "latency_ms_per_review": lat_ms,
            "max_abs_diff_vs_keras": round(max_diff, 5),
            "sample300_accuracy": round(float(accuracy_score(eval_sub["label"], (preds >= 0.5).astype(int))), 4),
            "sample300_f1": round(float(f1_score(eval_sub["label"], (preds >= 0.5).astype(int))), 4),
        }
        print(f"TFLite {tag}: {variants[tag]}")
    return variants

try:
    RESULTS["tflite_comparison"] = export_tflite_variants(lstm_pulse, len(vocab), MAX_LEN_DEFAULT)
except Exception as e:
    print("Saf TFLITE_BUILTINS başarısız, SELECT_TF_OPS yedek yolu deneniyor:", e)
    conv = tf.lite.TFLiteConverter.from_keras_model(lstm_pulse)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS, tf.lite.OpsSet.SELECT_TF_OPS]
    tfl_bytes = conv.convert()
    (MOD_DIR / "film_nabzi_lstm_dynamic.tflite").write_bytes(tfl_bytes)
    RESULTS["tflite_comparison"] = {"dynamic_flex_fallback": {"size_mb": round(len(tfl_bytes)/(1024*1024), 2), "note": str(e)}}

# Sözlük ve ön işleme ayarları
(MOD_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
prep_cfg = {
    "max_len": MAX_LEN_DEFAULT, "truncation": "post", "padding": "post",
    "oov_id": 1, "pad_id": 0, "vocab_size": len(vocab),
    "uncertain_low": 0.40, "uncertain_high": 0.60,
}
(MOD_DIR / "preprocessing_config.json").write_text(json.dumps(prep_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

# 25 yorumluk parity test dosyası (Flutter birebir doğrulama için)
parity_texts = [
    ("IŞIK harika ama senaryo hiç iyi değil 👍", "tr"),
    ("İYİ film değildi, zaman kaybı 😡", "tr"),
    ("Harika film 🤮", "tr"),
    ("Hiç fena değilmiş baya beğendim 🔥", "tr"),
    ("Film 124 dakika sürüyor.", "tr"),
    ("İlk başta sıkıcı sandım ama sonu efsaneydi 👏", "tr"),
    ("Çok kötü bir yapım, uyuyakaldım 😴", "tr"),
    ("cok guzel film kacirmayin", "tr"),
    ("Oyunculuk next level ama ending zayıf.", "mixed"),
    ("I loved this movie on IMDB, absolute masterpiece!", "en"),
    ("Total waste of time, terrible plot 👎", "en"),
    ("Not bad at all, actually really enjoyed it.", "en"),
    ("Amazing masterpiece 😴🤮", "en"),
    ("Great trailer, awful movie.", "en"),
    ("The acting was brilliant and music unforgettable.", "en"),
] + [(r.text[:180], "tr") for r in tr_test.head(5).itertuples()] + [(r.text[:180], "en") for r in en_test.head(5).itertuples()]

parity_rows = []
tfl_path = MOD_DIR / "film_nabzi_lstm_dynamic.tflite"
interp_p = tf.lite.Interpreter(model_path=str(tfl_path))
interp_p.allocate_tensors()
in_i, out_i = interp_p.get_input_details()[0]["index"], interp_p.get_output_details()[0]["index"]
for txt, lng in parity_texts:
    cln = clean_text(txt, lang=lng)
    arr = encode_texts([cln], vocab, MAX_LEN_DEFAULT)
    k_prob = float(lstm_pulse.predict(arr, verbose=0)[0][0])
    interp_p.set_tensor(in_i, arr)
    interp_p.invoke()
    t_prob = float(interp_p.get_tensor(out_i)[0][0])
    parity_rows.append({"text": txt, "lang": lng, "clean_text": cln, "keras_prob": round(k_prob, 5), "tflite_prob": round(t_prob, 5)})

(MOD_DIR / "parity_test_25.json").write_text(json.dumps(parity_rows, ensure_ascii=False, indent=2), encoding="utf-8")
(OUT_DIR / "results.json").write_text(json.dumps(RESULTS, ensure_ascii=False, indent=2), encoding="utf-8")

# Tüm çıktıları tek zip paketinde topla ve indir
zip_path = Path("film_nabzi_results.zip")
with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in OUT_DIR.rglob("*"):
        if p.is_file() and "xlmr_ckpt" not in str(p):
            zf.write(p, arcname=str(p.relative_to(OUT_DIR)))
print(f"Paket hazır: {zip_path} ({zip_path.stat().st_size / (1024*1024):.2f} MB)")

try:
    from google.colab import files
    files.download(str(zip_path))
except Exception:
    print("Yerel ortamda zip kaydedildi:", zip_path.resolve())
"""))

    nb.cells = cells
    with open(NB_PATH, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook written to {NB_PATH} ({len(cells)} cells)")


if __name__ == "__main__":
    build()
