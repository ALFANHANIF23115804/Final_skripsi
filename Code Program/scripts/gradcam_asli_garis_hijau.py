"""Grad-CAM selaras input model + garis hijau area tumor dari mask segmentasi BRISC.

Perbaikan:
  - Tidak lagi hardcode checkpoint usang (otomatis memakai checkpoint aktif terbaru jika
    --checkpoint tidak diberikan).
  - Heatmap disejajarkan dengan tampilan input model (crop + pad + resize + normalisasi)
    agar posisi kontur mask tumor dan heatmap Grad-CAM akurat 1:1.
  - Memakai ``run_manager.prepare_managed_output``: CSV indeks lama dibersihkan otomatis,
    gambar lama tetap aman di ``gambar/folder_1`` dan run baru masuk ``gambar/folder_2``, dst.

Jalankan (dari folder Code Program):
  python scripts/gradcam_asli_garis_hijau.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
for p in (str(ROOT), str(SCRIPTS_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import evaluate_per_class as epc  # noqa: E402
import run_manager as rm  # noqa: E402


def resolve_index_path(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"File gradcam_index.csv tidak ditemukan: {explicit}")
        return explicit.resolve()
    candidates = [
        ROOT / "results/per_class_evaluation/gradcam/gradcam_index.csv",
        *sorted((ROOT / "results").glob("per_class_evaluation*/gradcam/gradcam_index.csv"), reverse=True),
    ]
    for path in candidates:
        if path.is_file():
            return path.resolve()
    raise FileNotFoundError(
        "File gradcam_index.csv tidak ditemukan di results/per_class_evaluation*/gradcam/. "
        "Jalankan evaluate_per_class.py dahulu atau berikan --index secara eksplisit."
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", type=Path, default=None)
    ap.add_argument("--checkpoint", type=Path, default=None, help="Default: checkpoint aktif terbaru")
    ap.add_argument("--output-dir", type=Path, default=ROOT / "results/gradcam_garis_hijau")
    ap.add_argument(
        "--mask-dir",
        type=Path,
        default=ROOT / "brisc2025-v6/brisc2025/segmentation_task/test/masks",
    )
    args = ap.parse_args()

    index_path = resolve_index_path(args.index)
    ckpt = (args.checkpoint or epc.find_default_checkpoint(ROOT)).resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(f"Checkpoint tidak ditemukan: {ckpt}")

    managed = rm.prepare_managed_output(args.output_dir, with_images=True)
    out_compute = managed.compute_dir
    assert managed.image_dir is not None
    out_images = managed.image_dir

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, config, _classes, _info = epc.load_checkpoint(ckpt, device)
    image_size = int(config.get("image_size", 224))
    transform = epc.make_eval_transform(image_size)
    index = pd.read_csv(index_path)
    index = index[index["status"] == "created"].copy()
    if index.empty:
        raise RuntimeError(f"Tidak ada baris berstatus 'created' pada {index_path}")

    saved_paths: list[str] = []
    for _, row in index.iterrows():
        with Image.open(row["image_path"]) as src:
            original = src.convert("RGB")
        cam, layer, _ = epc.compute_gradcam(model, original, transform, device)
        model_view = epc.preprocess_brain_image(original, image_size)
        mask = epc.load_model_view_mask(row["image_path"], original, args.mask_dir, image_size)

        fig, axes = plt.subplots(1, 3, figsize=(14, 4.8), layout="constrained")
        axes[0].imshow(model_view)
        axes[0].set_title(
            f"Input model\nTrue: {row['true_label']}\n"
            f"Pred: {row['predicted_label']} ({float(row['confidence']):.3f})"
        )
        axes[1].imshow(model_view)
        heat = axes[1].imshow(cam, cmap="inferno", alpha=0.9, vmin=0, vmax=1)
        axes[1].set_title(f"Grad-CAM\nLayer: {layer}")
        axes[2].imshow(model_view)
        axes[2].imshow(cam, cmap="inferno", alpha=np.clip(cam * 0.75, 0, 0.75), vmin=0, vmax=1)
        axes[2].set_title("Overlay" + (" + area tumor (garis hijau)" if mask is not None else ""))
        if mask is not None:
            for ax in axes:
                epc.draw_mask_outline(ax, mask)
        for ax in axes:
            ax.axis("off")
        fig.colorbar(heat, ax=axes.ravel().tolist(), fraction=0.025, pad=0.02, label="relative activation")
        out = out_images / Path(row["output_path"]).name
        fig.savefig(out, dpi=180, bbox_inches="tight")
        plt.close(fig)
        saved_paths.append(str(out))
        print(("OK  " if mask is not None else "OK (tanpa mask) ") + out.name)

    index.drop(columns=["output_path"], errors="ignore").assign(output_path=saved_paths).to_csv(
        out_compute / "gradcam_index.csv", index=False
    )
    print(f"Komputasi tersimpan di: {out_compute}")
    print(f"Gambar tersimpan di   : {out_images}")


if __name__ == "__main__":
    main()
