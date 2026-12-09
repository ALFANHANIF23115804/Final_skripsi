"""Tabel eksperimen otomatis: nama run, SMOTE, seed, checkpoint, folder output, hasil test.

Membaca semua run di hasil_edgenext/ yang punya hasil test (01_baseline/metrics_test.json), lalu
mencocokkan folder evaluasi di results/ lewat model_info.json (checkpoint yang dievaluasi).

Jalankan (dari folder Code Program), setelah training dan evaluate_per_class.py selesai:
  python scripts/tabel_eksperimen.py [--sejak 20261125]
Output: results/experiment_table/tabel_eksperimen.{csv,md}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
HASIL = ROOT / "hasil_edgenext"
RESULTS = ROOT / "results"
OUT = RESULTS / "experiment_table"


def rel(p: Path) -> str:
    return str(p.relative_to(ROOT)).replace("\\", "/")


def read_json(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    except Exception:
        return {}


def seed_of(run: Path) -> str:
    for f in (run / "01_baseline/config.json", run / "04_comparison/experiment_config.json"):
        s = read_json(f).get("random_seed")
        if s is not None:
            return str(s)
    return "tidak tercatat"


def metrics(pred_csv: Path):
    if not pred_csv.exists():
        return None
    p = pd.read_csv(pred_csv)
    return (accuracy_score(p.true_label, p.predicted_label),
            f1_score(p.true_label, p.predicted_label, average="macro"),
            int((p.true_label != p.predicted_label).sum()))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sejak", default="20261119", help="hanya run dengan nama >= ini (YYYYMMDD)")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # folder evaluasi per kelas -> checkpoint yang dievaluasi
    eval_dirs = []
    for d in sorted(RESULTS.glob("per_class_evaluation*")):
        info = read_json(d / "model_info.json")
        ck = info.get("checkpoint") or info.get("checkpoint_path")
        if ck:
            eval_dirs.append((d, Path(ck).resolve(), read_json(d / "summary_metrics.json").get("tta")))

    rows = []
    for run in sorted(p for p in HASIL.iterdir() if p.is_dir() and p.name >= a.sejak):
        base = run / "01_baseline"
        if not (base / "metrics_test.json").exists():
            rows.append(dict(run=run.name, SMOTE="Ya" if (run / "smote_sources.csv").exists() else "Tidak",
                             seed=seed_of(run), checkpoint="tidak ada", folder_training=rel(run), tahap="-",
                             TTA="-", akurasi="-", macro_F1="-", gambar_salah="-", folder_evaluasi="-",
                             catatan="run tidak selesai (tanpa hasil test)"))
            continue
        smote = "Ya" if (run / "smote_sources.csv").exists() else "Tidak"
        ck = base / "best_model.pt"
        ck_s = rel(ck) if ck.exists() else "tidak ada"
        for tahap, folder in [("baseline", base), ("final (setelah tuning)", run / "03_final")]:
            m = metrics(folder / "predictions_test.csv")
            if m:
                rows.append(dict(run=run.name, SMOTE=smote, seed=seed_of(run),
                                 checkpoint=ck_s if tahap == "baseline" else "(sama run; tidak disimpan terpisah)",
                                 folder_training=rel(run), tahap=tahap, TTA="sesuai config run",
                                 akurasi=f"{m[0]:.3f}", macro_F1=f"{m[1]:.4f}", gambar_salah=m[2],
                                 folder_evaluasi="-", catatan=""))
        # evaluasi per kelas terpisah (evaluate_per_class.py)
        for d, ckpt, tta in eval_dirs:
            if ckpt == ck.resolve():
                m = metrics(d / "predictions.csv")
                rows.append(dict(run=run.name, SMOTE=smote, seed=seed_of(run), checkpoint=ck_s,
                                 folder_training=rel(run), tahap="evaluasi per kelas",
                                 TTA="Ya" if tta else "Tidak",
                                 akurasi=f"{m[0]:.3f}" if m else "-", macro_F1=f"{m[1]:.4f}" if m else "-",
                                 gambar_salah=m[2] if m else "-", folder_evaluasi=rel(d), catatan=""))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "tabel_eksperimen.csv", index=False, encoding="utf-8-sig")
    lines = ["# Tabel eksperimen", "",
             "Data: BRISC2025. Split: hapus duplikat hash, lalu 80/20 stratified (seed 42). SMOTE hanya pada train.", "",
             "| Run | SMOTE | Seed | Tahap | TTA | Akurasi | Macro F1 | Salah | Checkpoint | Folder output | Folder evaluasi |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['run']} | {r['SMOTE']} | {r['seed']} | {r['tahap']} | {r['TTA']} | {r['akurasi']} | "
                     f"{r['macro_F1']} | {r['gambar_salah']} | `{r['checkpoint']}` | `{r['folder_training']}` | `{r['folder_evaluasi']}` |")
    (OUT / "tabel_eksperimen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
