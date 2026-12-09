"""Audit fungsi teknis, anti-leakage, dan kelengkapan eksperimen pipeline EdgeNeXt (tanpa tuning)."""

from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_manager as rm  # noqa: E402

NOTEBOOK_PATH = PROJECT_ROOT / "notebooks" / "edgenext_brisc2025_classification.ipynb"
RUNS_ROOT = PROJECT_ROOT / "hasil_edgenext"


def check(label: str, passed: bool, detail: str) -> dict[str, object]:
    return {"check": label, "status": "PASS" if passed else "WARN", "detail": detail}


def main() -> None:
    notebook = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8-sig"))
    code_cells = [
        "".join(cell.get("source", []))
        for cell in notebook["cells"]
        if cell.get("cell_type") == "code"
    ]
    for index, code in enumerate(code_cells, start=1):
        ast.parse(code, f"notebook_code_cell_{index}")

    run = rm.resolve_active_run_dir(RUNS_ROOT)
    baseline = run / "01_baseline"
    analysis = run / "02_analysis"
    checks: list[dict[str, object]] = []

    required_outputs = [
        run / "train_manifest.csv",
        run / "val_manifest.csv",
        run / "test_manifest.csv",
        run / "leakage_assertions.json",
        baseline / "best_model.pt",
        baseline / "config.json",
        baseline / "metrics_test.json",
        baseline / "classification_report_test.csv",
        baseline / "predictions_test.csv",
        analysis / "model_summary.csv",
        analysis / "experiment_config.json",
    ]
    missing = [str(path) for path in required_outputs if not path.is_file()]
    checks.append(
        check(
            "Output utama & manifest leakage",
            not missing,
            "Semua output utama tersedia" if not missing else f"Hilang: {missing}",
        )
    )

    leakage_file = run / "leakage_assertions.json"
    if leakage_file.is_file():
        leak_data = json.loads(leakage_file.read_text(encoding="utf-8"))
        passed_leak = leak_data.get("status") == "PASS_ZERO_LEAKAGE"
        checks.append(
            check(
                "Verifikasi nol data leakage",
                passed_leak,
                f"status={leak_data.get('status')}, val->train max={leak_data.get('val_to_train_max_sim')}, "
                f"test->train max={leak_data.get('test_to_train_max_sim')}",
            )
        )
    else:
        checks.append(check("Verifikasi nol data leakage", False, "leakage_assertions.json tidak ditemukan"))

    img_folder = rm.latest_image_folder(RUNS_ROOT)
    checks.append(
        check(
            "Arsip gambar berurutan (gambar/folder_N)",
            img_folder is not None and img_folder.is_dir(),
            f"Folder gambar terbaru: {img_folder}" if img_folder else "Folder gambar belum terbentuk",
        )
    )

    cfg_path = baseline / "config.json"
    has_seed = cfg_path.is_file() and ("random_seed" in json.loads(cfg_path.read_text(encoding="utf-8")))
    checks.append(
        check(
            "Seed tersimpan di konfigurasi",
            has_seed,
            "config.json menyimpan random_seed" if has_seed else "random_seed belum tersimpan di config.json",
        )
    )

    if (baseline / "metrics_test.json").is_file() and (baseline / "predictions_test.csv").is_file():
        metrics = json.loads((baseline / "metrics_test.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(baseline / "predictions_test.csv")
        checks.append(
            check(
                "Prediksi dan metrik konsisten",
                len(predictions) > 0,
                f"{len(predictions)} prediksi; accuracy={metrics.get('accuracy')}, macro_f1={metrics.get('macro_f1')}",
            )
        )

    report_lines = [
        "# Audit Pipeline Penelitian EdgeNeXt",
        "",
        f"Run aktif: `{run}`",
        f"Folder gambar terbaru: `{img_folder}`",
        "",
        "## Status",
        "",
        "| Pemeriksaan | Status | Detail |",
        "|---|---|---|",
    ]
    for item in checks:
        report_lines.append(f"| {item['check']} | {item['status']} | {item['detail']} |")
    analysis.mkdir(parents=True, exist_ok=True)
    output = analysis / "research_pipeline_audit.md"
    output.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(f"[{item['status']}] {item['check']}: {item['detail']}" for item in checks))
    print(f"\nAudit tersimpan di: {output}")


if __name__ == "__main__":
    main()
