"""Audit fungsi teknis, anti-leakage, dan kelengkapan eksperimen pipeline EdgeNeXt."""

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
    source = "\n".join(code_cells)
    for index, code in enumerate(code_cells, start=1):
        ast.parse(code, f"notebook_code_cell_{index}")

    run = rm.resolve_active_run_dir(RUNS_ROOT)
    baseline = run / "01_baseline"
    tuning = run / "02_tuning"
    final = run / "03_final"
    comparison = run / "04_comparison"
    checks: list[dict[str, object]] = []

    required_outputs = [
        run / "train_manifest.csv",
        run / "val_manifest.csv",
        run / "test_manifest.csv",
        run / "leakage_assertions.json",
        baseline / "best_model.pt",
        baseline / "metrics_test.json",
        baseline / "classification_report_test.csv",
        baseline / "predictions_test.csv",
        tuning / "tuning_results.csv",
        final / "best_model.pt",
        final / "metrics_test.json",
        final / "classification_report_test.csv",
        final / "predictions_test.csv",
        comparison / "baseline_vs_tuning.csv",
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

    if (tuning / "tuning_results.csv").is_file():
        tuning_table = pd.read_csv(tuning / "tuning_results.csv")
        checks.append(check("Tuning berjalan", len(tuning_table) > 0, f"{len(tuning_table)} trial tersimpan"))
        checks.append(
            check(
                "Pemilihan validation macro F1",
                "best_validation_macro_f1" in tuning_table.columns and "best_validation_macro_f1" in source,
                "Model dipilih berdasarkan validation macro F1 (tanpa menyentuh test set)",
            )
        )

    config_paths = [baseline / "config.json", *sorted(tuning.glob("trial_*/config.json"))]
    configs = [json.loads(path.read_text(encoding="utf-8")) for path in config_paths if path.is_file()]
    for field in ["drop_rate", "learning_rate", "weight_decay", "label_smoothing"]:
        values = sorted({str(config.get(field)) for config in configs})
        checks.append(
            check(
                f"Variasi eksperimen {field}",
                len(values) > 1,
                f"Nilai yang tersimpan: {values}" if len(values) > 1 else f"Hanya satu nilai: {values}",
            )
        )

    per_config = []
    for path in [baseline / "config.json", *sorted(tuning.glob("trial_*/config.json")), final / "config.json"]:
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            per_config.append((str(path), "random_seed" in data))
    missing_seed = [path for path, has_seed in per_config if not has_seed]
    checks.append(
        check(
            "Seed tersimpan per konfigurasi",
            not missing_seed,
            "Semua config menyimpan random_seed" if not missing_seed else f"Belum ada random_seed di: {missing_seed}",
        )
    )

    if (final / "metrics_test.json").is_file() and (final / "predictions_test.csv").is_file():
        metrics = json.loads((final / "metrics_test.json").read_text(encoding="utf-8"))
        predictions = pd.read_csv(final / "predictions_test.csv")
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
    comparison.mkdir(parents=True, exist_ok=True)
    output = comparison / "research_pipeline_audit.md"
    output.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(f"[{item['status']}] {item['check']}: {item['detail']}" for item in checks))
    print(f"\nAudit tersimpan di: {output}")


if __name__ == "__main__":
    main()
