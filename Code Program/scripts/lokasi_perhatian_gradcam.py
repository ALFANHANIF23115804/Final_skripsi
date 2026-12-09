"""Ke mana perhatian Grad-CAM jatuh? Bagi massa CAM menjadi 4 daerah (pada citra input model):
tumor+sekitarnya, jaringan otak, tepi tengkorak/kulit, dan latar belakang di luar kepala.

Perbaikan:
  - Tidak lagi hardcode run usang; otomatis menemukan seluruh hasil evaluasi yang aktif.
  - Komputasi lama di ``results/gradcam_attention`` dibersihkan otomatis saat re-run.

Jalankan (dari folder Code Program):
  python scripts/lokasi_perhatian_gradcam.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_per_class as epc  # noqa: E402
import run_manager as rm  # noqa: E402

MASK_DIR = ROOT / "brisc2025-v6/brisc2025/segmentation_task/test/masks"
OUT_BASE = ROOT / "results" / "gradcam_attention"
SIZE = 224
RIM_PX = 14


def regions(view: Image.Image, tumor: np.ndarray) -> dict[str, np.ndarray]:
    gray = np.asarray(view.convert("L"), dtype=np.float32)
    head = ndi.binary_fill_holes(ndi.binary_opening(gray > 25, iterations=2))
    inner = ndi.binary_erosion(head, iterations=RIM_PX)
    near = ndi.binary_dilation(tumor, iterations=16)
    return {
        "tumor+sekitar": near,
        "otak (bagian dalam)": inner & ~near,
        "tepi tengkorak/kulit": head & ~inner & ~near,
        "latar luar kepala": ~head & ~near,
    }


def _discover_runs() -> dict[str, tuple[Path, Path]]:
    found: dict[str, tuple[Path, Path]] = {}
    for eval_dir in sorted((ROOT / "results").glob("per_class_evaluation*")):
        csv_path = eval_dir / "gradcam" / "gradcam_mask_overlap.csv"
        info_path = eval_dir / "model_info.json"
        if not (csv_path.is_file() and info_path.is_file()):
            continue
        info = json.loads(info_path.read_text(encoding="utf-8"))
        ck = info.get("checkpoint") or info.get("checkpoint_path")
        if ck and Path(ck).is_file():
            found[eval_dir.name] = (Path(ck), csv_path)
    return found


def main() -> None:
    runs = _discover_runs()
    if not runs:
        raise FileNotFoundError(
            "Tidak ada pasangan checkpoint + gradcam_mask_overlap.csv yang tersedia. "
            "Jalankan notebook training lalu evaluate_per_class.py terlebih dahulu."
        )

    managed = rm.prepare_managed_output(OUT_BASE, with_images=False)
    out_dir = managed.compute_dir

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for name, (ckpt, csv_path) in runs.items():
        model, cfg, _c, _i = epc.load_checkpoint(ckpt, dev)
        image_size = int(cfg.get("image_size", SIZE))
        tf = epc.make_eval_transform(image_size)
        frame = pd.read_csv(csv_path)
        rows = []
        for _, r in frame.iterrows():
            m = MASK_DIR / f"{Path(r.image_path).stem}.png"
            if not m.is_file() or not Path(r.image_path).is_file():
                continue
            with Image.open(r.image_path) as s:
                original = s.convert("RGB")
            with Image.open(m) as mm:
                tumor = epc.mask_to_model_view(original, mm, image_size)
            cam, _l, _p = epc.compute_gradcam(model, original, tf, dev)
            reg = regions(epc.preprocess_brain_image(original, image_size), tumor)
            total = cam.sum() + 1e-9
            row = {"run": name, "correct": bool(r.correct)}
            for k, v in reg.items():
                row[k] = float(cam[v].sum() / total)
                row["luas " + k] = float(v.mean())
            rows.append(row)
        if rows:
            out.append(pd.DataFrame(rows))
        print("selesai", name, len(rows))

    if not out:
        raise RuntimeError("Tidak ada sampel yang berhasil diproses untuk analisis lokasi perhatian Grad-CAM.")

    df = pd.concat(out, ignore_index=True)
    out_csv = out_dir / "lokasi_perhatian_gradcam.csv"
    df.to_csv(out_csv, index=False)
    keys = ["tumor+sekitar", "otak (bagian dalam)", "tepi tengkorak/kulit", "latar luar kepala"]
    for sub, title in [(df, "SEMUA"), (df[df.correct], "PREDIKSI BENAR")]:
        print(f"\n{title}: persen massa Grad-CAM per daerah (median); [luas daerah, median]")
        g = sub.groupby("run")
        print((g[keys].median() * 100).round(1).to_string())
        print((g[["luas " + k for k in keys]].median() * 100).round(1).to_string())
    print("\nDisimpan di:", out_csv)


if __name__ == "__main__":
    main()
