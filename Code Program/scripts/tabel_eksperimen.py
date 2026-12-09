"""Tabel eksperimen otomatis: nama run, SMOTE, seed, checkpoint, folder output, hasil test (tanpa tuning)."""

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
    for f in (
        run / "01_baseline/config.json",
        run / "02_analysis/experiment_config.json",
    ):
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
        m = metrics(base / "predictions_test.csv")
        if m:
            rows.append(
                dict(
                    run=run.name,
                    SMOTE=smote,
                    seed=seed_of(run),
                    checkpoint=ck_s,
                    folder_training=rel(run),
                    tahap="edgenext",
                    TTA=tta_label(base),
                    akurasi=f"{m[0]:.4f}",
                    macro_F1=f"{m[1]:.4f}",
                    gambar_salah=m[2],
                    folder_evaluasi="-",
                    catatan="",
                )
            )
        for d, ckpt, tta in eval_dirs:
            if ckpt == ck.resolve():
                m_eval = metrics(d / "predictions.csv")
                rows.append(
                    dict(
                        run=run.name,
                        SMOTE=smote,
                        seed=seed_of(run),
                        checkpoint=ck_s,
                        folder_training=rel(run),
                        tahap="evaluasi per kelas",
                        TTA="Ya" if tta else "Tidak",
                        akurasi=f"{m_eval[0]:.4f}" if m_eval else "-",
                        macro_F1=f"{m_eval[1]:.4f}" if m_eval else "-",
                        gambar_salah=m_eval[2] if m_eval else "-",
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
