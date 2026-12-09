"""Analisis kesalahan pasangan kelas dari hasil evaluasi EdgeNeXt aktif (tanpa tuning)."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_manager as rm  # noqa: E402


def detect_plane(path: str) -> str:
    tokens = set(re.split(r"[_\-.]+", Path(path).name.lower()))
    if "axial" in tokens or "ax" in tokens:
        return "axial"
    if "coronal" in tokens or "co" in tokens:
        return "coronal"
    if "sagittal" in tokens or "sa" in tokens:
        return "sagittal"
    return "unknown"


def load_metrics(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=None, help="Folder run hasil_edgenext; default: run aktif terbaru")
    parser.add_argument("--output", type=Path, default=None, help="Folder output analisis")
    args = parser.parse_args()

    runs_root = PROJECT_ROOT / "hasil_edgenext"
    run = (args.run or rm.resolve_active_run_dir(runs_root)).resolve()
    model_dir = run / "01_baseline"
    analysis_dir = run / "02_analysis"
    output_base = (args.output or analysis_dir / "error_pair_analysis").resolve()

    managed = rm.prepare_managed_output(output_base, with_images=False)
    output = managed.compute_dir

    predictions = pd.read_csv(model_dir / "predictions_test.csv")
    predictions["plane"] = predictions["image_path"].map(detect_plane)
    predictions["confidence_band"] = pd.cut(
        predictions["confidence"],
        bins=[-float("inf"), 0.70, 0.90, float("inf")],
        labels=["low_<0.70", "medium_0.70-0.90", "high_>0.90"],
    )
    wrong = predictions[~predictions["correct"].astype(bool)].copy()
    wrong.to_csv(output / "misclassified_detailed.csv", index=False)

    pair = (
        wrong.groupby(["true_label", "predicted_label"], as_index=False)
        .agg(
            errors=("image_path", "size"),
            mean_confidence=("confidence", "mean"),
            min_confidence=("confidence", "min"),
            max_confidence=("confidence", "max"),
        )
        .sort_values("errors", ascending=False)
    )
    pair.to_csv(output / "error_pairs_detailed.csv", index=False)

    pair_plane = (
        wrong.groupby(["true_label", "predicted_label", "plane"], as_index=False)
        .size()
        .rename(columns={"size": "errors"})
        .sort_values("errors", ascending=False)
    )
    pair_plane.to_csv(output / "error_pairs_by_plane.csv", index=False)

    confidence = (
        wrong.groupby("confidence_band", observed=False, as_index=False)
        .size()
        .rename(columns={"size": "errors"})
    )
    confidence.to_csv(output / "error_confidence_bands.csv", index=False)

    metrics = load_metrics(model_dir / "metrics_test.json")

    report_lines = [
        "# Analisis Kesalahan Pasangan Kelas EdgeNeXt",
        "",
        f"Run: `{run}`",
        "",
        "## Ringkasan hasil nyata",
        "",
        f"- Accuracy: `{metrics.get('accuracy', 'tidak tersedia')}`",
        f"- Macro F1: `{metrics.get('macro_f1', 'tidak tersedia')}`",
        f"- Total kesalahan: `{len(wrong)}` dari `{len(predictions)}` gambar",
        "",
        "## Pasangan kelas yang tertukar",
        "",
        "| Kelas sebenarnya | Prediksi | Jumlah | Confidence rata-rata |",
        "|---|---|---:|---:|",
    ]
    if pair.empty:
        report_lines.append("| Tidak ada | Tidak ada | 0 | - |")
    else:
        for row in pair.itertuples(index=False):
            report_lines.append(
                f"| {row.true_label} | {row.predicted_label} | {int(row.errors)} | {row.mean_confidence:.4f} |"
            )
    report_lines += [
        "",
        "## Artefak",
        "",
        "- `misclassified_detailed.csv`: seluruh prediksi salah dengan confidence dan orientasi.",
        "- `error_pairs_detailed.csv`: ringkasan error per pasangan kelas.",
        "- `error_pairs_by_plane.csv`: error per pasangan dan orientasi.",
        "- `error_confidence_bands.csv`: error berdasarkan rentang confidence.",
    ]
    (output / "error_pair_analysis.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print(f"Run dianalisis: {run}")
    print(f"Total error: {len(wrong)} / {len(predictions)}")
    print(pair.to_string(index=False) if not pair.empty else "Tidak ada error")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
