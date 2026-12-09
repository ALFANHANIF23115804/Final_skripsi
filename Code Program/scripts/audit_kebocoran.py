"""Audit kebocoran data (data leakage) BRISC2025 + induk gambar SMOTE.

Pemeriksaan:
  1. Rekonstruksi pembagian data PERSIS seperti notebook (hapus duplikat hash train-test dan
     internal, lalu split 80/20 stratified seed 42) dan cocokkan dengan split_summary tiap run.
  2. Hash SHA-256 identik antar train / val / test.
  3. Kemiripan gambar (korelasi piksel ternormalisasi pada 48x48): test->train dan val->train.
     Dua irisan dari pasien yang sama biasanya sangat mirip, sedangkan BRISC tidak punya patient_id.
  4. Induk gambar sintetis SMOTE harus hanya dari train (bukan val/test).

Jalankan (dari folder Code Program):
  python scripts/audit_kebocoran.py
Output: results/leakage_audit/
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_per_class as epc  # noqa: E402

CLASSES = ["glioma", "meningioma", "no_tumor", "pituitary"]
DATA = ROOT / "brisc2025-v6/brisc2025/classification_task"
OUT = ROOT / "results/leakage_audit"
SEED, VAL_SIZE, GRID = 42, 0.20, 48
_RUNS = sorted(p for p in (ROOT / "hasil_edgenext").iterdir() if p.is_dir() and p.name >= "20261119")
# run SMOTE terbaru (yang punya smote_sources.csv) dan semua run terbaru untuk cek split
SMOTE_RUN = next((p for p in reversed(_RUNS) if (p / "smote_sources.csv").exists()), ROOT / "hasil_edgenext/_tidak_ada")
RUNS_FOR_SPLIT_CHECK = [p.name for p in _RUNS if (p / "split_summary.csv").exists()]


def vectors(paths: list[str]) -> np.ndarray:
    out = np.empty((len(paths), GRID * GRID), dtype=np.float32)
    for i, p in enumerate(paths):
        with Image.open(p) as s:
            view = epc.preprocess_brain_image(s.convert("RGB"), 224)
        v = np.asarray(view.convert("L").resize((GRID, GRID), Image.Resampling.BILINEAR), dtype=np.float32).ravel()
        out[i] = (v - v.mean()) / (v.std() + 1e-6)
    return out


def best_match(query: np.ndarray, ref: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    best_v = np.empty(len(query), dtype=np.float32)
    best_i = np.empty(len(query), dtype=np.int64)
    for s in range(0, len(query), 256):
        sim = query[s:s + 256] @ ref.T / query.shape[1]
        best_i[s:s + 256] = sim.argmax(axis=1)
        best_v[s:s + 256] = sim.max(axis=1)
    return best_v, best_i


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []

    def add(name, value, status, note=""):
        checks.append({"pemeriksaan": name, "nilai": value, "status": status, "catatan": note})
        print(f"[{status:4s}] {name}: {value}  {note}", flush=True)

    raw_train = epc.scan_split(DATA, "train", CLASSES).rename(columns={"true_label": "label"})
    test = epc.scan_split(DATA, "test", CLASSES).rename(columns={"true_label": "label"})

    # --- 1. rekonstruksi split seperti notebook
    test_hashes = set(test["file_sha256"])
    no_test_dup = raw_train[~raw_train["file_sha256"].isin(test_hashes)]
    clean = no_test_dup.drop_duplicates("file_sha256", keep="first").reset_index(drop=True)
    train, val = train_test_split(clean, test_size=VAL_SIZE, stratify=clean["label"], random_state=SEED)
    train, val = train.reset_index(drop=True), val.reset_index(drop=True)
    add("train mentah", len(raw_train), "info")
    add("duplikat hash train-test dibuang dari train", len(raw_train) - len(no_test_dup), "info")
    add("duplikat hash internal train dibuang", len(no_test_dup) - len(clean), "info")
    add("setelah split: train / val / test", f"{len(train)} / {len(val)} / {len(test)}", "info")

    for run in RUNS_FOR_SPLIT_CHECK:
        f = ROOT / "hasil_edgenext" / run / "split_summary.csv"
        if not f.exists():
            add(f"cocok dengan split_summary {run}", "file tidak ada", "WARN")
            continue
        s = pd.read_csv(f, index_col=0)
        ok = (s["train"].reindex(CLASSES).tolist() == train["label"].value_counts().reindex(CLASSES).tolist()
              and s["validation"].reindex(CLASSES).tolist() == val["label"].value_counts().reindex(CLASSES).tolist())
        add(f"rekonstruksi cocok dengan split_summary {run}", ok, "PASS" if ok else "WARN",
            "" if ok else "jumlah per kelas berbeda: run itu memakai versi notebook/pembersihan lain")

    # --- 2. hash identik antar split
    h = {"train": set(train["file_sha256"]), "val": set(val["file_sha256"]), "test": set(test["file_sha256"])}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        n = len(h[a] & h[b])
        add(f"hash identik {a} vs {b}", n, "PASS" if n == 0 else "FAIL")
    n = int(test["file_sha256"].duplicated().sum())
    add("duplikat hash di dalam test", n, "PASS" if n == 0 else "WARN", "tidak membocorkan, tetapi menggandakan bobot sampel yang sama")

    # --- 3. kemiripan gambar (proksi pasien yang sama)
    print("menghitung vektor gambar ...", flush=True)
    vt, vv, vs = vectors(train["image_path"].tolist()), vectors(val["image_path"].tolist()), vectors(test["image_path"].tolist())
    rows = []
    for name, q, ref_df, ref in [("val->train", vv, train, vt), ("test->train", vs, train, vt), ("test->val", vs, val, vv)]:
        pass
    sim_val, idx_val = best_match(vv, vt)
    sim_test, idx_test = best_match(vs, vt)
    sim_tv, idx_tv = best_match(vs, vv)
    summary = []
    for name, sim in [("val -> train", sim_val), ("test -> train", sim_test), ("test -> val", sim_tv)]:
        row = {"pasangan": name, "median_kemiripan_maks": round(float(np.median(sim)), 3)}
        for t in (0.90, 0.95, 0.98):
            row[f"% >= {t}"] = round(float((sim >= t).mean() * 100), 1)
        summary.append(row)
    sim_df = pd.DataFrame(summary)
    sim_df.to_csv(OUT / "kemiripan_antar_split.csv", index=False)
    print("\nKemiripan gambar terdekat (korelasi piksel; 1 = identik):\n", sim_df.to_string(index=False))

    pairs = pd.DataFrame({
        "test_file": test["filename"], "test_label": test["label"],
        "mirip_dengan_train": train["filename"].iloc[idx_test].to_numpy(),
        "train_label": train["label"].iloc[idx_test].to_numpy(),
        "kemiripan": sim_test,
    })
    pairs["label_sama"] = pairs["test_label"] == pairs["train_label"]
    pairs.sort_values("kemiripan", ascending=False).to_csv(OUT / "test_vs_train_terdekat.csv", index=False)
    high = pairs[pairs["kemiripan"] >= 0.95]
    add("test dengan kembaran (>=0,95) di train", f"{len(high)} dari {len(test)}",
        "PASS" if len(high) == 0 else "WARN", f"label sama pada {int(high['label_sama'].sum())} dari {len(high)}")
    med_v, med_t = float(np.median(sim_val)), float(np.median(sim_test))
    add("median kemiripan val->train vs test->train", f"{med_v:.3f} vs {med_t:.3f}",
        "WARN" if med_v - med_t > 0.03 else "PASS",
        "val jauh lebih mirip train daripada test: val kemungkinan berbagi pasien dengan train, sehingga skor val optimistis"
        if med_v - med_t > 0.03 else "val dan test sama mirip dengan train")

    # hubungan dengan hasil prediksi (run SMOTE dan tanpa SMOTE)
    for run in ("20261119_011920", "20261123_140114"):
        p = ROOT / "hasil_edgenext" / run / "01_baseline/predictions_test.csv"
        if not p.exists():
            continue
        pr = pd.read_csv(p)
        pr["test_file"] = pr["image_path"].map(lambda x: Path(x).name)
        m = pr.merge(pairs[["test_file", "kemiripan"]], on="test_file")
        m["tinggi"] = m["kemiripan"] >= 0.90
        g = m.groupby("tinggi")["correct"].agg(["size", "sum"])
        add(f"{run}: salah pada test mirip train (>=0,90) / tidak",
            f"{int((~m[m.tinggi].correct).sum())} dari {int(m.tinggi.sum())} / {int((~m[~m.tinggi].correct).sum())} dari {int((~m.tinggi).sum())}",
            "info")

    # --- 4. induk SMOTE
    src_file = SMOTE_RUN / "smote_sources.csv"
    if src_file.exists():
        src = pd.read_csv(src_file)
        parents = set(src["parent_a"]).union(set(src["parent_b"]))
        paths = {k: set(df["image_path"]) for k, df in [("train", train), ("val", val), ("test", test)]}
        in_val, in_test = len(parents & paths["val"]), len(parents & paths["test"])
        not_train = len(parents - paths["train"])
        add("induk SMOTE: jumlah gambar induk unik", len(parents), "info", f"untuk {len(src)} gambar sintetis")
        add("induk SMOTE berasal dari val", in_val, "PASS" if in_val == 0 else "FAIL")
        add("induk SMOTE berasal dari test", in_test, "PASS" if in_test == 0 else "FAIL")
        add("induk SMOTE di luar train", not_train, "PASS" if not_train == 0 else "FAIL")
        # hash induk vs hash test (kopi identik test di train)
        ph = set(train[train["image_path"].isin(parents)]["file_sha256"])
        add("induk SMOTE dengan hash sama seperti test", len(ph & h["test"]), "PASS" if not (ph & h["test"]) else "FAIL")
    else:
        add("smote_sources.csv", "tidak ditemukan", "WARN")

    pd.DataFrame(checks).to_csv(OUT / "audit_kebocoran.csv", index=False)
    print("\nDisimpan di", OUT)


if __name__ == "__main__":
    main()
