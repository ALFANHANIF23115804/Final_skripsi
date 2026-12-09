"""Tabel eksperimen otomatis: nama run, SMOTE, seed, checkpoint, folder output, hasil test.

Mendukung folder run ``hasil_edgenext/current`` maupun run timestamped, dan otomatis
membersihkan komputasi lama di ``results/experiment_table`` saat dijalankan ulang.

Jalankan (dari folder Code Program):
  python scripts/tabel_eksperimen.py
Output: results/experiment_table/tabel_eksperimen.{csv,md}
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_manager as rm  # noqa: E402

HASIL = ROOT / "hasil_edgenext"
RESULTS = ROOT / "results"
OUT_BASE = RESULTS / "experiment_table"


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT)).replace("\\", "/")
    except ValueError:
        return str(p).replace("\\", "/")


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
    return (
        accuracy_score(p.true_label, p.predicted_label),
        f1_score(p.true_label, p.predicted_label, average="macro"),
        int((p.true_label != p.predicted_label).sum()),
    )


def tta_label(folder: Path) -> str:
    val = read_json(folder / "metrics_test.json").get("tta")
    if isinstance(val, bool):
        return "Ya" if val else "Tidak"
    return "sesuai config run"


def best_tuned_checkpoint(run: Path) -> Path | None:
    final_ck = run / "03_final" / "best_model.pt"
    if final_ck.is_file():
        return final_ck
    tuning_csv = run / "02_tuning" / "tuning_results.csv"
    if tuning_csv.is_file():
        try:
            tdf = pd.read_csv(tuning_csv)
            if not tdf.empty and "trial" in tdf.columns:
                trial_id = int(tdf.iloc[0]["trial"])
                cand = run / "02_tuning" / f"trial_{trial_id}" / "best_model.pt"
                if cand.is_file():
                    return cand
        except Exception:
            pass
    trials = sorted((run / "02_tuning").glob("trial_*/best_model.pt"))
    return trials[0] if trials else None


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sejak", default="", help="opsional filter nama run timestamp >= YYYYMMDD")
    a = ap.parse_args()

    managed = rm.prepare_managed_output(OUT_BASE, with_images=False)
    out_dir = managed.compute_dir

    if not HASIL.is_dir():
        raise FileNotFoundError(f"Folder hasil_edgenext tidak ditemukan: {HASIL}")

    eval_dirs = []
    for d in sorted(RESULTS.glob("per_class_evaluation*")):
        info = read_json(d / "model_info.json")
        ck = info.get("checkpoint") or info.get("checkpoint_path")
        if ck:
            eval_dirs.append((d, Path(ck).resolve(), read_json(d / "summary_metrics.json").get("tta")))

    rows = []
    for run in rm.discover_all_run_dirs(HASIL):
        if a.sejak and run.name != "current" and run.name < a.sejak:
            continue
        base = run / "01_baseline"
        smote = "Ya" if (run / "smote_sources.csv").exists() else "Tidak"
        if not (base / "metrics_test.json").exists():
            rows.append(
                dict(
                    run=run.name,
                    SMOTE=smote,
                    seed=seed_of(run),
                    checkpoint="tidak ada",
                    folder_training=rel(run),
                    tahap="-",
                    TTA="-",
                    akurasi="-",
                    macro_F1="-",
                    gambar_salah="-",
                    folder_evaluasi="-",
                    catatan="run tidak selesai (tanpa hasil test)",
                )
            )
            continue
        ck = base / "best_model.pt"
        ck_s = rel(ck) if ck.exists() else "tidak ada"
        tuned_ck = best_tuned_checkpoint(run)
        tuned_ck_s = rel(tuned_ck) if tuned_ck is not None else "(tidak ada checkpoint tuning)"
        for tahap, folder in [("baseline", base), ("final (setelah tuning)", run / "03_final")]:
            m = metrics(folder / "predictions_test.csv")
            if m:
                rows.append(
                    dict(
                        run=run.name,
                        SMOTE=smote,
                        seed=seed_of(run),
                        checkpoint=ck_s if tahap == "baseline" else tuned_ck_s,
                        folder_training=rel(run),
                        tahap=tahap,
                        TTA=tta_label(folder),
                        akurasi=f"{m[0]:.4f}",
                        macro_F1=f"{m[1]:.4f}",
                        gambar_salah=m[2],
                        folder_evaluasi="-",
                        catatan="",
                    )
                )
        run_checkpoints = {ck.resolve(): ck_s}
        if tuned_ck is not None:
            run_checkpoints[tuned_ck.resolve()] = tuned_ck_s
        for tck in (run / "02_tuning").glob("trial_*/best_model.pt"):
            run_checkpoints[tck.resolve()] = rel(tck)
        for d, ckpt, tta in eval_dirs:
            if ckpt in run_checkpoints:
                m = metrics(d / "predictions.csv")
                rows.append(
                    dict(
                        run=run.name,
                        SMOTE=smote,
                        seed=seed_of(run),
                        checkpoint=run_checkpoints[ckpt],
                        folder_training=rel(run),
                        tahap="evaluasi per kelas",
                        TTA="Ya" if tta else "Tidak",
                        akurasi=f"{m[0]:.4f}" if m else "-",
                        macro_F1=f"{m[1]:.4f}" if m else "-",
                        gambar_salah=m[2] if m else "-",
                        folder_evaluasi=rel(d),
                        catatan="",
                    )
                )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "tabel_eksperimen.csv", index=False, encoding="utf-8-sig")
    lines = [
        "# Tabel eksperimen",
        "",
        "Data: BRISC2025. Split: deduplikasi exact SHA-256 + near-duplicate prep 48x48 (normal + horizontal flip, >=0.95) + penghapusan klaster transitif test + 80/20 StratifiedGroupKFold (seed 42). SMOTE hanya pada data train asli.",
        "",
        "| Run | SMOTE | Seed | Tahap | TTA | Akurasi | Macro F1 | Salah | Checkpoint | Folder output | Folder evaluasi |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['run']} | {r['SMOTE']} | {r['seed']} | {r['tahap']} | {r['TTA']} | {r['akurasi']} | "
            f"{r['macro_F1']} | {r['gambar_salah']} | `{r['checkpoint']}` | `{r['folder_training']}` | `{r['folder_evaluasi']}` |"
        )
    (out_dir / "tabel_eksperimen.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
