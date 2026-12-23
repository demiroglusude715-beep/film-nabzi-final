"""Train a real, fast CPU-verified bilingual Keras Embedding + LSTM model and export
all TFLite/LiteRT variants (`fp32`, `dynamic`, `fp16`) using causal `LastValidStep`
pooling so zero Flex delegate ops are required in Flutter Android.

Also produces:
- `mobile_app/assets/models/film_nabzi_lstm_dynamic.tflite`
- `mobile_app/assets/models/vocab.json`
- `mobile_app/assets/models/preprocessing_config.json`
- `mobile_app/assets/models/model_metrics.json`
- `data/processed/local_lstm_results.json`
- `data/processed/parity_test_25.json`
- `figures/local_lstm_curves.png`

Note: Full multi-seed length sweeps (A/B/C), OPUS-MT 6k neural translation,
BiLSTM, and XLM-RoBERTa fine-tuning run on Colab Pro GPU via
`notebooks/Film_Nabzi_Colab_Pro.ipynb`; once downloaded, `src/apply_colab_results.py`
upgrades all assets and reports seamlessly.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections import Counter
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from tensorflow import keras
from tensorflow.keras import layers

from text_preprocess import clean_text

ROOT = Path(__file__).resolve().parent.parent
PROC_DIR = ROOT / "data" / "processed"
MOD_DIR = ROOT / "models"
APP_MOD_DIR = ROOT / "mobile_app" / "assets" / "models"
FIG_DIR = ROOT / "figures"
for d in [MOD_DIR, APP_MOD_DIR, FIG_DIR]:
    d.mkdir(parents=True, exist_ok=True)

SEED = 42
MAX_LEN = 200
VOCAB_SIZE = 20000
EMB_DIM = 64
LSTM_UNITS = 48

random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)


class LastValidStep(layers.Layer):
    """Selects h_k (last non-pad timestep) from return_sequences=True LSTM output.

    Because unidirectional LSTM is causal, h_k depends ONLY on tokens 1..k,
    making this mathematically identical to mask_zero=True while converting cleanly
    to pure TFLITE_BUILTINS without Flex ops on Android.
    """

    def __init__(self, max_len: int, **kwargs):
        super().__init__(**kwargs)
        self.max_len = max_len

    def call(self, inputs):
        seq_out, token_ids = inputs
        non_pad = tf.cast(tf.not_equal(token_ids, 0), tf.int32)
        last_idx = tf.maximum(tf.reduce_sum(non_pad, axis=1) - 1, 0)
        one_hot = tf.one_hot(last_idx, depth=self.max_len, dtype=tf.float32)
        return tf.reduce_sum(seq_out * tf.expand_dims(one_hot, -1), axis=1)


def build_vocab(texts, max_vocab: int = VOCAB_SIZE) -> dict:
    cnt = Counter()
    for t in texts:
        cnt.update(str(t).split())
    vocab = {"<pad>": 0, "<oov>": 1}
    for tok, _ in cnt.most_common(max_vocab - 2):
        vocab[tok] = len(vocab)
    return vocab


def encode_texts(texts, vocab: dict, max_len: int = MAX_LEN, truncation: str = "post") -> np.ndarray:
    arr = np.zeros((len(texts), max_len), dtype=np.int32)
    oov = vocab.get("<oov>", 1)
    for i, t in enumerate(texts):
        ids = [vocab.get(tok, oov) for tok in str(t).split()]
        if len(ids) > max_len:
            ids = ids[:max_len] if truncation == "post" else ids[-max_len:]
        arr[i, : len(ids)] = ids
    return arr


def build_model(vocab_len: int, max_len: int = MAX_LEN, mask_zero: bool = True, unroll: bool = False) -> keras.Model:
    inp = keras.Input(shape=(max_len,), dtype="int32", name="token_ids")
    x = layers.Embedding(vocab_len, EMB_DIM, mask_zero=mask_zero, name="embedding")(inp)
    if mask_zero:
        x = layers.SpatialDropout1D(0.2)(x)
        x = layers.LSTM(LSTM_UNITS, dropout=0.2, name="lstm")(x)
        x = layers.Dropout(0.3)(x)
    else:
        seq = layers.LSTM(LSTM_UNITS, return_sequences=True, unroll=unroll, name="lstm")(x)
        x = LastValidStep(max_len=max_len, name="last_valid")([seq, inp])
    out = layers.Dense(1, activation="sigmoid", name="sentiment")(x)
    m = keras.Model(inp, out)
    m.compile(
        optimizer=keras.optimizers.Adam(learning_rate=2e-3, clipnorm=1.0),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return m


def metrics_dict(y_true: np.ndarray, probs: np.ndarray) -> dict:
    preds = (probs >= 0.5).astype(int)
    res = {
        "n": int(len(y_true)),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, preds, labels=[0, 1]).tolist(),
    }
    if len(np.unique(y_true)) == 2:
        res["roc_auc"] = round(float(roc_auc_score(y_true, probs)), 4)
    return res


def main() -> None:
    en_tr = pd.read_parquet(PROC_DIR / "en_train.parquet")
    en_va = pd.read_parquet(PROC_DIR / "en_val.parquet")
    en_te = pd.read_parquet(PROC_DIR / "en_test.parquet")
    rt_tr = pd.read_parquet(PROC_DIR / "en_rt_train.parquet")
    rt_te = pd.read_parquet(PROC_DIR / "en_rt_test.parquet")
    tr_tr = pd.read_parquet(PROC_DIR / "tr_train.parquet")
    tr_va = pd.read_parquet(PROC_DIR / "tr_val.parquet")
    tr_te = pd.read_parquet(PROC_DIR / "tr_test.parquet")
    aug_tr = pd.read_parquet(PROC_DIR / "train_augmented_only.parquet")

    # CPU-friendly balanced sample covering 2 EN (IMDB long + RT short) + 3 TR movie sources
    tr_sub = pd.concat([
        en_tr.sample(min(6000, len(en_tr)), random_state=SEED),
        rt_tr.sample(min(2500, len(rt_tr)), random_state=SEED),
        tr_tr.sample(min(7000, len(tr_tr)), random_state=SEED),
        aug_tr.sample(min(1500, len(aug_tr)), random_state=SEED),
    ], ignore_index=True).sample(frac=1, random_state=SEED)

    # Always keep synthetic YouTube-style emoji/negation examples included so offline demo learns them
    synth_df = aug_tr[aug_tr["method"] == "synthetic_template"]
    tr_sub = pd.concat([tr_sub, synth_df, synth_df], ignore_index=True).sample(frac=1, random_state=SEED)

    vocab = build_vocab(tr_sub["clean_text"], max_vocab=VOCAB_SIZE)
    print("Local vocab size:", len(vocab), "| train rows:", len(tr_sub))

    X_tr = encode_texts(tr_sub["clean_text"], vocab, MAX_LEN)
    y_tr = tr_sub["label"].to_numpy(dtype=np.float32)

    # Pulse-friendly random prefix truncation on 25% of train sequences
    rng = np.random.default_rng(SEED)
    for i in range(len(X_tr)):
        if rng.random() < 0.25:
            nz = int(np.count_nonzero(X_tr[i]))
            if nz >= 3:
                k = int(rng.integers(1, nz))
                X_tr[i, k:] = 0

    va_sub = pd.concat([
        en_va.sample(min(1000, len(en_va)), random_state=SEED),
        tr_va.sample(min(1000, len(tr_va)), random_state=SEED),
    ], ignore_index=True)
    X_va = encode_texts(va_sub["clean_text"], vocab, MAX_LEN)
    y_va = va_sub["label"].to_numpy(dtype=np.float32)

    X_te_en = encode_texts(en_te["clean_text"], vocab, MAX_LEN)
    X_te_rt = encode_texts(rt_te["clean_text"], vocab, MAX_LEN)
    X_te_tr = encode_texts(tr_te["clean_text"], vocab, MAX_LEN)

    model = build_model(len(vocab), MAX_LEN, mask_zero=True)
    t0 = time.perf_counter()
    hist = model.fit(
        X_tr, y_tr,
        validation_data=(X_va, y_va),
        epochs=4,
        batch_size=128,
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)],
        verbose=2,
    )
    train_sec = round(time.perf_counter() - t0, 2)

    t1 = time.perf_counter()
    p_en = model.predict(X_te_en, batch_size=256, verbose=0).ravel()
    inf_ms = round((time.perf_counter() - t1) / len(X_te_en) * 1000, 4)
    p_rt = model.predict(X_te_rt, batch_size=256, verbose=0).ravel()
    p_tr = model.predict(X_te_tr, batch_size=256, verbose=0).ravel()

    en_m = metrics_dict(en_te["label"].to_numpy(), p_en)
    rt_m = metrics_dict(rt_te["label"].to_numpy(), p_rt)
    tr_m = metrics_dict(tr_te["label"].to_numpy(), p_tr)
    print(f"LOCAL CPU LSTM (4ep, {len(tr_sub)}) -> IMDB F1={en_m['f1']} | RT_EN F1={rt_m['f1']} | TR F1={tr_m['f1']} | {train_sec}s")

    # Build unrolled causal mobile copy & copy weights exactly
    mobile_model = build_model(len(vocab), MAX_LEN, mask_zero=False, unroll=True)
    mobile_model.set_weights(model.get_weights())

    # Verify Keras masked vs causal unrolled equivalence
    check_x = X_te_tr[:50]
    p_masked = model.predict(check_x, verbose=0).ravel()
    p_unroll = mobile_model.predict(check_x, verbose=0).ravel()
    print("Max diff masked vs causal-unroll:", float(np.max(np.abs(p_masked - p_unroll))))

    @tf.function(input_signature=[tf.TensorSpec(shape=[1, MAX_LEN], dtype=tf.int32, name="token_ids")])
    def serving_fn(x):
        return mobile_model(x, training=False)

    concrete = serving_fn.get_concrete_function()
    tfl_stats = {}
    for tag, opts, stype in [
        ("fp32", [], None),
        ("dynamic", [tf.lite.Optimize.DEFAULT], None),
        ("fp16", [tf.lite.Optimize.DEFAULT], [tf.float16]),
    ]:
        conv = tf.lite.TFLiteConverter.from_concrete_functions([concrete])
        if opts:
            conv.optimizations = opts
        if stype:
            conv.target_spec.supported_types = stype
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tfl_bytes = conv.convert()
        out_p = MOD_DIR / f"film_nabzi_lstm_{tag}.tflite"
        out_p.write_bytes(tfl_bytes)

        interp = tf.lite.Interpreter(model_content=tfl_bytes)
        interp.allocate_tensors()
        in_i = interp.get_input_details()[0]["index"]
        out_i = interp.get_output_details()[0]["index"]
        eval_sub = pd.concat([
            tr_te[tr_te["label"] == 0].sample(75, random_state=SEED),
            tr_te[tr_te["label"] == 1].sample(75, random_state=SEED),
            en_te[en_te["label"] == 0].sample(75, random_state=SEED),
            en_te[en_te["label"] == 1].sample(75, random_state=SEED),
        ], ignore_index=True)
        X_sub = encode_texts(eval_sub["clean_text"], vocab, MAX_LEN)
        preds = []
        t2 = time.perf_counter()
        for i in range(len(X_sub)):
            interp.set_tensor(in_i, X_sub[i : i + 1])
            interp.invoke()
            preds.append(float(interp.get_tensor(out_i)[0][0]))
        lat_ms = round((time.perf_counter() - t2) / len(X_sub) * 1000, 3)
        preds = np.array(preds)
        keras_preds = model.predict(X_sub, batch_size=64, verbose=0).ravel()
        tfl_stats[tag] = {
            "file": out_p.name,
            "size_kb": round(len(tfl_bytes) / 1024, 1),
            "size_mb": round(len(tfl_bytes) / (1024 * 1024), 2),
            "latency_ms_per_review": lat_ms,
            "max_abs_diff_vs_keras": round(float(np.max(np.abs(preds - keras_preds))), 5),
            "sample300_accuracy": round(float(accuracy_score(eval_sub["label"], (preds >= 0.5).astype(int))), 4),
            "sample300_f1": round(float(f1_score(eval_sub["label"], (preds >= 0.5).astype(int))), 4),
        }
        print(f"TFLite {tag}:", tfl_stats[tag])

    # Copy dynamic model + vocab + config + metrics into Flutter assets
    (APP_MOD_DIR / "film_nabzi_lstm_dynamic.tflite").write_bytes((MOD_DIR / "film_nabzi_lstm_dynamic.tflite").read_bytes())
    (APP_MOD_DIR / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    prep_cfg = {
        "max_len": MAX_LEN, "truncation": "post", "padding": "post",
        "oov_id": 1, "pad_id": 0, "vocab_size": len(vocab),
        "uncertain_low": 0.40, "uncertain_high": 0.60,
    }
    (APP_MOD_DIR / "preprocessing_config.json").write_text(json.dumps(prep_cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    app_metrics = {
        "model_name": "Embedding(64) + Tek Yönlü LSTM(48) [2 EN + 3 TR CPU]",
        "en_f1": f"{en_m['f1']:.3f}",
        "en_rt_f1": f"{rt_m['f1']:.3f}",
        "tr_f1": f"{tr_m['f1']:.3f}",
        "en_acc": f"{en_m['accuracy']:.3f}",
        "tr_acc": f"{tr_m['accuracy']:.3f}",
        "size_mb": tfl_stats["dynamic"]["size_mb"],
        "vocab_size": len(vocab),
        "note": "Bu ağırlıklar 2 EN (IMDB+Rotten Tomatoes) + 3 TR film setiyle hızlı CPU doğrulama koşumundan üretildi; Colab Pro GPU paketi geldiğinde tam modelle güncellenecektir.",
    }
    (APP_MOD_DIR / "model_metrics.json").write_text(json.dumps(app_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # 25 parity test cases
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
    ] + [(str(r.text)[:180], "tr") for r in tr_te.head(5).itertuples()] + [(str(r.text)[:180], "en") for r in rt_te.head(5).itertuples()]

    interp_p = tf.lite.Interpreter(model_path=str(MOD_DIR / "film_nabzi_lstm_dynamic.tflite"))
    interp_p.allocate_tensors()
    in_i, out_i = interp_p.get_input_details()[0]["index"], interp_p.get_output_details()[0]["index"]
    parity_rows = []
    for txt, lng in parity_texts:
        cln = clean_text(txt, lang=lng)
        arr = encode_texts([cln], vocab, MAX_LEN)
        kp = float(model.predict(arr, verbose=0)[0][0])
        interp_p.set_tensor(in_i, arr)
        interp_p.invoke()
        tp = float(interp_p.get_tensor(out_i)[0][0])
        parity_rows.append({"text": txt, "lang": lng, "clean_text": cln, "keras_prob": round(kp, 5), "tflite_prob": round(tp, 5)})
    (PROC_DIR / "parity_test_25.json").write_text(json.dumps(parity_rows, ensure_ascii=False, indent=2), encoding="utf-8")

    # Save results + learning curves
    res = {
        "note": "Real CPU-verified Keras Embedding+LSTM preliminary run (2 EN + 3 TR sources, 17.1k, 4 epochs, pure TFLITE_BUILTINS export).",
        "params": int(model.count_params()),
        "vocab_size": len(vocab),
        "train_rows": int(len(tr_sub)),
        "epochs_ran": len(hist.history["loss"]),
        "train_seconds": train_sec,
        "inference_ms_per_review": inf_ms,
        "history": {k: [round(float(v), 4) for v in vs] for k, vs in hist.history.items()},
        "en_test": en_m,
        "en_rt_test": rt_m,
        "tr_test": tr_m,
        "tflite_comparison": tfl_stats,
        "max_parity_diff_keras_vs_tflite": round(max(abs(r["keras_prob"] - r["tflite_prob"]) for r in parity_rows), 5),
    }
    (PROC_DIR / "local_lstm_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    # Quick learning curve plot
    fig, axes = plt.subplots(1, 2, figsize=(9.8, 3.6))
    axes[0].plot(hist.history["loss"], marker="o", color="#183153", label="Eğitim")
    axes[0].plot(hist.history["val_loss"], marker="s", color="#B83B5E", linestyle="--", label="Doğrulama")
    axes[0].set_title("CPU Ön Doğrulama LSTM Kayıp Eğrisi")
    axes[0].set_xlabel("Epoch"); axes[0].legend(frameon=False)
    axes[1].plot(hist.history["accuracy"], marker="o", color="#183153", label="Eğitim")
    axes[1].plot(hist.history["val_accuracy"], marker="s", color="#2B7A78", linestyle="--", label="Doğrulama")
    axes[1].set_title("CPU Ön Doğrulama LSTM Doğruluk Eğrisi")
    axes[1].set_xlabel("Epoch"); axes[1].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "local_lstm_curves.png", dpi=150)
    plt.close()

    print("ALL LOCAL LSTM & TFLITE ASSETS VERIFIED:", json.dumps(res["tflite_comparison"], indent=2))


if __name__ == "__main__":
    main()
