"""Apply downloaded Google Colab Pro results (`film_nabzi_results.zip`) into the repo.

Usage:
    python src/apply_colab_results.py path/to/film_nabzi_results.zip

What it does:
1. Extracts `results.json`, `figures/*`, and `models/*` safely.
2. Replaces Flutter bundled offline assets (`film_nabzi_lstm_dynamic.tflite`,
   `vocab.json`, `preprocessing_config.json`, and `model_metrics.json`).
3. Prints a consistency summary comparing key EN/TR metrics so report, PPTX,
   notebook, and mobile app stay 100% synchronized.
"""

from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit("Kullanım: python src/apply_colab_results.py film_nabzi_results.zip")
    zip_path = Path(sys.argv[1]).resolve()
    if not zip_path.exists():
        raise SystemExit(f"Dosya bulunamadı: {zip_path}")

    dest = ROOT / "data" / "colab_results"
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(dest)

    results_file = dest / "results.json"
    if not results_file.exists():
        raise SystemExit("Arşiv içinde results.json bulunamadı.")
    results = json.loads(results_file.read_text(encoding="utf-8"))

    # Copy TFLite & vocab into Flutter app assets (merged notebook puts them under uygulama/, older under models/)
    app_mod = ROOT / "mobile_app" / "assets" / "models"
    app_mod.mkdir(parents=True, exist_ok=True)

    def _find_asset(fname: str) -> Path | None:
        for sub in ("uygulama", "models"):
            cand = dest / sub / fname
            if cand.exists():
                return cand
        return None

    for fname in ["film_nabzi_lstm_dynamic.tflite", "vocab.json", "preprocessing_config.json"]:
        src = _find_asset(fname)
        if src is not None:
            shutil.copy2(src, app_mod / fname)

    parity_src = _find_asset("parity_test_25.json")
    if parity_src is not None:
        shutil.copy2(parity_src, ROOT / "data" / "processed" / "parity_test_25.json")

    # Copy charts
    fig_src = dest / "figures"
    if fig_src.exists():
        for png in fig_src.glob("*.png"):
            shutil.copy2(png, ROOT / "figures" / png.name)

    # Update Flutter About-screen metrics JSON with REAL Colab Pro scores
    pulse = results.get("lstm_pulse_trained", {})
    tfl = results.get("tflite_comparison", {}).get("dynamic", {})
    prep = json.loads((app_mod / "preprocessing_config.json").read_text(encoding="utf-8"))
    app_metrics = {
        "model_name": "Embedding(128) + Tek Yönlü LSTM(64) [Colab Pro GPU]",
        "en_f1": f"{pulse['en_test']['f1']:.4f}" if "en_test" in pulse else "[DOLDURULACAK]",
        "tr_f1": f"{pulse['tr_test']['f1']:.4f}" if "tr_test" in pulse else "[DOLDURULACAK]",
        "en_acc": f"{pulse['en_test']['accuracy']:.4f}" if "en_test" in pulse else "[DOLDURULACAK]",
        "tr_acc": f"{pulse['tr_test']['accuracy']:.4f}" if "tr_test" in pulse else "[DOLDURULACAK]",
        "size_mb": tfl.get("size_mb", "-"),
        "vocab_size": prep.get("vocab_size", "-"),
        "note": "Colab Pro GPU çalıştırmasından aktarılan gerçek test skorlarıdır.",
    }
    (app_mod / "model_metrics.json").write_text(json.dumps(app_metrics, ensure_ascii=False, indent=2), encoding="utf-8")

    # Also drop unified summary copy for Stage 10 report/PPTX regeneration
    shutil.copy2(results_file, ROOT / "data" / "processed" / "colab_results.json")
    print("Colab sonuçları başarıyla işlendi:")
    print(json.dumps(app_metrics, ensure_ascii=False, indent=2))
    print("Şimdi `python src/generate_report_pdf.py` ve `python src/generate_presentation_pptx.py` çalıştırarak PDF/PPTX çıktılarını güncelleyebilirsin.")


if __name__ == "__main__":
    main()
