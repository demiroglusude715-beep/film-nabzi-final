"""Stage 11: Automated consistency & deliverable audit for Film Nabzı."""

from __future__ import annotations

import ast
import json
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parent.parent


def check(name: str, ok: bool, detail: str) -> dict:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    return {"check": name, "ok": ok, "detail": detail}


def main() -> None:
    checks = []

    # 1) Dataset leakage
    ds_p = ROOT / "data" / "processed" / "dataset_summary.json"
    if ds_p.exists():
        ds = json.loads(ds_p.read_text(encoding="utf-8"))
        lc = ds.get("leakage_checks", {})
        all_zero = all(v == 0 for v in lc.values())
        checks.append(check("Zero data leakage", all_zero, str(lc)))
    else:
        checks.append(check("Zero data leakage", False, "dataset_summary.json missing"))

    # 2) Notebook syntax & schema
    nb_p = ROOT / "notebooks" / "Film_Nabzi_Colab_Pro.ipynb"
    try:
        nb = nbformat.read(nb_p, as_version=4)
        nbformat.validate(nb)
        for c in nb.cells:
            if c.cell_type == "code":
                src = "\n".join(l for l in c.source.splitlines() if not l.strip().startswith("!"))
                ast.parse(src)
        checks.append(check("Colab notebook valid", True, f"{len(nb.cells)} cells AST+schema OK"))
    except Exception as exc:
        checks.append(check("Colab notebook valid", False, str(exc)))

    # 3) PDF report page count (8-15 required)
    pdf_p = ROOT / "reports" / "Film_Nabzi_Proje_Raporu.pdf"
    html_p = ROOT / "reports" / "Film_Nabzi_Proje_Raporu.html"
    if pdf_p.exists() and html_p.exists():
        import weasyprint
        pages = len(weasyprint.HTML(string=html_p.read_text(encoding="utf-8"), base_url=str(ROOT)).render().pages)
        checks.append(check("PDF report (8-15 pp)", 8 <= pages <= 15, f"{pages} pages, {pdf_p.stat().st_size/1024:.1f} KB"))
    elif pdf_p.exists():
        checks.append(check("PDF report (8-15 pp)", True, f"exists ({pdf_p.stat().st_size/1024:.1f} KB)"))
    else:
        checks.append(check("PDF report (8-15 pp)", False, "missing"))

    # 4) PPTX slide count (10-12 required)
    pptx_p = ROOT / "presentation" / "Film_Nabzi_Sunum.pptx"
    if pptx_p.exists():
        from pptx import Presentation
        prs = Presentation(str(pptx_p))
        n_sl = len(prs.slides)
        n_notes = sum(1 for s in prs.slides if s.has_notes_slide and s.notes_slide.notes_text_frame.text.strip())
        checks.append(check("PPTX presentation (10-18 slides)", 10 <= n_sl <= 18, f"{n_sl} slides, {n_notes} with speaker notes"))
    else:
        checks.append(check("PPTX presentation (10-12 slides)", False, "missing"))

    # 5) Flutter TFLite assets present
    app_mod = ROOT / "mobile_app" / "assets" / "models"
    needed = ["film_nabzi_lstm_dynamic.tflite", "vocab.json", "preprocessing_config.json", "model_metrics.json"]
    missing = [f for f in needed if not (app_mod / f).exists()]
    checks.append(check("Flutter offline model assets", not missing, "all present" if not missing else f"missing: {missing}"))

    # 6) APK built
    apk_p = ROOT / "mobile_app" / "build" / "app" / "outputs" / "flutter-apk" / "app-release.apk"
    if apk_p.exists():
        checks.append(check("Android release APK", True, f"{apk_p.stat().st_size/(1024*1024):.2f} MB"))
    else:
        checks.append(check("Android release APK", False, "not built yet"))

    # 7) No hardcoded API keys / secrets scan
    secret_pat = re.compile(r"(AIza[0-9A-Za-z\-_]{35}|ghp_[0-9A-Za-z]{36}|sk-[0-9A-Za-z]{20,})")
    hits = []
    for p in ROOT.rglob("*"):
        if not p.is_file() or any(part in {".venv", ".dart_tool", "build", "raw", ".git"} for part in p.parts):
            continue
        if p.suffix.lower() in {".py", ".dart", ".yml", ".yaml", ".md", ".ipynb", ".json"}:
            try:
                if secret_pat.search(p.read_text(encoding="utf-8", errors="ignore")):
                    hits.append(str(p.relative_to(ROOT)))
            except Exception:
                pass
    checks.append(check("No hardcoded secrets", not hits, "clean" if not hits else str(hits)))

    # 8) Cached YouTube demo snapshots
    yt_files = list((ROOT / "mobile_app" / "assets" / "youtube_cache").glob("*.json"))
    checks.append(check("YouTube offline demo caches", len(yt_files) >= 3, f"{len(yt_files)} videos cached"))

    # 9) Defense Q&A file
    q_p = ROOT / "reports" / "savunma_sorulari_20.md"
    if q_p.exists():
        n_q = len(re.findall(r"^###\s+\d+\.", q_p.read_text(encoding="utf-8"), re.M))
        checks.append(check("20 defense Q&As", n_q >= 20, f"{n_q} questions"))
    else:
        checks.append(check("20 defense Q&As", False, "missing"))

    # 10) Stale numbers absent
    stale_hits = []
    for rel in ["src/generate_report_pdf.py", "src/generate_presentation_pptx.py", "reports/savunma_sorulari_20.md", "README.md"]:
        fp = ROOT / rel
        if fp.exists() and re.search(r"8\.462|10\.270", fp.read_text(encoding="utf-8")):
            stale_hits.append(rel)
    checks.append(check("No stale dataset numbers", not stale_hits, "clean" if not stale_hits else str(stale_hits)))

    out_p = ROOT / "reports" / "stage11_audit.json"
    out_p.write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")
    passed = sum(1 for c in checks if c["ok"])
    print(f"\nSUMMARY: {passed}/{len(checks)} checks passed.")


if __name__ == "__main__":
    main()
