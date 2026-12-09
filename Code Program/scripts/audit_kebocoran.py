"""Audit kebocoran data (data leakage) menyeluruh untuk BRISC2025 + induk SMOTE.

Pemeriksaan:
  1. Memuat manifest aktif (`hasil_edgenext/current/{train,val,test}_manifest.csv`) bila ada,
     atau merekonstruksi pembagian data menggunakan ``data_pipeline.build_leakage_free_splits``.
  2. Hash SHA-256 identik antar train / val / test dan konflik label.
  3. Kemiripan citra ter-preprocess 48x48 (NORMAL + HORIZONTAL FLIP):
     val -> train, test -> train, dan test -> val (wajib 0 pasangan >= 0.95).
  4. Group ID disjointness antara train dan validation.
  5. Induk gambar sintetis SMOTE harus 100% berasal dari train asli (bukan val/test).

Manajemen output:
  - Komputasi lama di ``results/leakage_audit`` otomatis dihapus saat re-run.

Jalankan (dari folder Code Program):
  python scripts/audit_kebocoran.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import data_pipeline as dp  # noqa: E402
import run_manager as rm  # noqa: E402

OUT_BASE = ROOT / "results" / "leakage_audit"


def main() -> None:
    managed = rm.prepare_managed_output(OUT_BASE, with_images=False)
    out_dir = managed.compute_dir
    data_dir = dp.resolve_data_dir(ROOT)

    checks: list[dict] = []

    def add(name: str, value, status: str, note: str = "") -> None:
        checks.append({"pemeriksaan": name, "nilai": value, "status": status, "catatan": note})
        print(f"[{status:4s}] {name}: {value}  {note}", flush=True)

    runs = rm.discover_all_run_dirs(ROOT / "hasil_edgenext")
    active_run: Path | None = None
    if (ROOT / "hasil_edgenext" / "current").is_dir():
        active_run = ROOT / "hasil_edgenext" / "current"
    elif runs:
        active_run = runs[-1]

    used_saved_manifest = (
        active_run is not None
        and (active_run / "train_manifest.csv").is_file()
        and (active_run / "val_manifest.csv").is_file()
        and (active_run / "test_manifest.csv").is_file()
    )

    if used_saved_manifest:
        assert active_run is not None
        train_full = pd.read_csv(active_run / "train_manifest.csv")
        train = (
            train_full[~train_full["synthetic"].astype(bool)].reset_index(drop=True)
            if "synthetic" in train_full.columns
            else train_full.reset_index(drop=True)
        )
        val = pd.read_csv(active_run / "val_manifest.csv").reset_index(drop=True)
        test = pd.read_csv(active_run / "test_manifest.csv").reset_index(drop=True)
        add("sumber split diaudit", str(active_run), "info", "membaca manifest nyata dari run aktif")
    else:
        bundle = dp.build_leakage_free_splits(
            data_dir,
            class_names=dp.CLASS_NAMES,
            val_size=0.20,
            seed=42,
            near_dup_threshold=dp.NEAR_DUP_THRESHOLD,
            verify_images=False,
        )
        train, val, test = bundle.train_df, bundle.val_df, bundle.test_df
        add("sumber split diaudit", "rekonstruksi data_pipeline.py", "info", "belum ada manifest run aktif")
        add("duplikat exact train-test dibuang", len(bundle.removed_exact_test_dup_df), "info")
        add("duplikat exact internal train dibuang", len(bundle.removed_internal_dup_df), "info")
        add("klaster near-duplicate train-test dibuang", len(bundle.removed_near_test_cluster_df), "info")

    add("jumlah sampel aktif (train_asli / val / test)", f"{len(train)} / {len(val)} / {len(test)}", "info")

    # 1. Path & hash overlap
    p = {k: {str(Path(x).resolve()) for x in df["image_path"]} for k, df in [("train", train), ("val", val), ("test", test)]}
    h = {
        k: {str(x) for x in df["file_sha256"] if str(x).strip()}
        for k, df in [("train", train), ("val", val), ("test", test)]
    }
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        np_ov = len(p[a] & p[b])
        nh_ov = len(h[a] & h[b])
        add(f"path identik {a} vs {b}", np_ov, "PASS" if np_ov == 0 else "FAIL")
        add(f"hash SHA-256 identik {a} vs {b}", nh_ov, "PASS" if nh_ov == 0 else "FAIL")

    if "group_id" in train.columns and "group_id" in val.columns:
        g_ov = len(set(train["group_id"].dropna()) & set(val["group_id"].dropna()))
        add("irisan group_id train vs val", g_ov, "PASS" if g_ov == 0 else "FAIL")

    n_test_dup = int(test["file_sha256"].duplicated().sum())
    add(
        "duplikat hash internal di dalam test resmi",
        n_test_dup,
        "PASS" if n_test_dup == 0 else "INFO",
        "test resmi dipertahankan utuh; metrik test deduplikasi juga dilaporkan terpisah",
    )

    # 2. Kemiripan visual 48x48 (normal + horizontal flip)
    print("Menghitung deskriptor citra ter-preprocess 48x48 (normal + horizontal flip)...", flush=True)
    v_tr, vf_tr = dp.compute_descriptors(train["image_path"], grid=dp.DESCRIPTOR_GRID)
    v_va, vf_va = dp.compute_descriptors(val["image_path"], grid=dp.DESCRIPTOR_GRID)
    v_te, _ = dp.compute_descriptors(test["image_path"], grid=dp.DESCRIPTOR_GRID)

    sim_val, _ = dp.max_pairwise_similarity(v_va, v_tr, vf_tr)
    sim_test, idx_test = dp.max_pairwise_similarity(v_te, v_tr, vf_tr)
    sim_tv, _ = dp.max_pairwise_similarity(v_te, v_va, vf_va)

    summary_rows = []
    for name, sim in [("val -> train", sim_val), ("test -> train", sim_test), ("test -> val", sim_tv)]:
        row = {
            "pasangan": name,
            "maks_kemiripan": round(float(sim.max()), 4) if len(sim) else 0.0,
            "median_kemiripan_maks": round(float(np.median(sim)), 4) if len(sim) else 0.0,
        }
        for t in (0.90, 0.95, 0.98):
            row[f"jumlah >= {t}"] = int((sim >= t).sum())
            row[f"% >= {t}"] = round(float((sim >= t).mean() * 100), 2) if len(sim) else 0.0
        summary_rows.append(row)
    sim_df = pd.DataFrame(summary_rows)
    sim_df.to_csv(out_dir / "kemiripan_antar_split.csv", index=False)
    print("\nKemiripan citra terdekat (prep 48x48, normal + hflip; 1 = identik):\n", sim_df.to_string(index=False))

    pairs = pd.DataFrame(
        {
            "test_file": test["filename"],
            "test_label": test["label"],
            "mirip_dengan_train": train["filename"].iloc[idx_test].to_numpy(),
            "train_label": train["label"].iloc[idx_test].to_numpy(),
            "kemiripan": sim_test,
        }
    )
    pairs["label_sama"] = pairs["test_label"] == pairs["train_label"]
    pairs.sort_values("kemiripan", ascending=False).to_csv(out_dir / "test_vs_train_terdekat.csv", index=False)

    thr = dp.NEAR_DUP_THRESHOLD
    for name, sim in [("val->train", sim_val), ("test->train", sim_test), ("test->val", sim_tv)]:
        leaked = int((sim >= thr).sum())
        add(
            f"kebocoran visual {name} (>= {thr}, normal+hflip)",
            leaked,
            "PASS" if leaked == 0 else "FAIL",
            f"max={float(sim.max()):.4f}, median={float(np.median(sim)):.4f}",
        )

    med_v, med_t = float(np.median(sim_val)), float(np.median(sim_test))
    add(
        "selisih median kemiripan val->train vs test->train",
        f"{med_v:.4f} vs {med_t:.4f} (delta={med_v - med_t:+.4f})",
        "PASS" if (med_v - med_t) <= 0.03 else "WARN",
        "distribusi val setara dengan test (tidak bias optimistis)"
        if (med_v - med_t) <= 0.03
        else "val terlalu mirip train dibanding test",
    )

    # 3. Audit induk SMOTE jika ada
    if active_run is not None and (active_run / "smote_sources.csv").is_file():
        src = pd.read_csv(active_run / "smote_sources.csv")
        if src.empty:
            add("induk SMOTE", "0 sampel sintetis", "PASS")
        else:
            smote_check = dp.assert_smote_zero_leakage(src, train, val, test)
            add("induk SMOTE berasal dari val", smote_check["parents_in_val"], "PASS")
            add("induk SMOTE berasal dari test", smote_check["parents_in_test"], "PASS")
            add("induk SMOTE di luar train asli", smote_check["parents_outside_train"], "PASS")
    else:
        add("smote_sources.csv", "tidak aktif / belum ada run SMOTE", "info")

    # 4. Verifikasi prediksi run aktif terhadap skor kemiripan (jika tersedia)
    if active_run is not None:
        for stage in ("01_baseline", "03_final"):
            pred_file = active_run / stage / "predictions_test.csv"
            if pred_file.is_file():
                pr = pd.read_csv(pred_file)
                pr["test_file"] = pr["image_path"].map(lambda x: Path(x).name)
                m = pr.merge(pairs[["test_file", "kemiripan"]], on="test_file")
                m["tinggi"] = m["kemiripan"] >= 0.90
                m_corr = m["correct"].astype(bool)
                add(
                    f"{active_run.name}/{stage}: salah pada test mirip (>=0.90) / tidak",
                    f"{int((~m_corr[m.tinggi]).sum())}/{int(m.tinggi.sum())} vs {int((~m_corr[~m.tinggi]).sum())}/{int((~m.tinggi).sum())}",
                    "info",
                )

    result_df = pd.DataFrame(checks)
    result_df.to_csv(out_dir / "audit_kebocoran.csv", index=False)
    print("\nHasil audit kebocoran tersimpan di:", out_dir)

    failed = result_df[result_df["status"] == "FAIL"]
    if not failed.empty:
        raise SystemExit(f"AUDIT GAGAL: ditemukan {len(failed)} pemeriksaan berstatus FAIL!")


if __name__ == "__main__":
    main()
