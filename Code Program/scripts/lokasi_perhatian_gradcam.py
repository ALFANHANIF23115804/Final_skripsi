"""Ke mana perhatian Grad-CAM jatuh? Bagi massa CAM menjadi 4 daerah (pada citra yang dilihat model):
tumor+sekitarnya, jaringan otak, tepi tengkorak/kulit, dan latar belakang di luar kepala.

Jalankan (dari folder Code Program):
  python scripts/lokasi_perhatian_gradcam.py
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from PIL import Image
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import evaluate_per_class as epc  # noqa: E402

RUNS = {
    "tanpa SMOTE": (ROOT / "hasil_edgenext/20261119_011920/01_baseline/best_model.pt",
                    ROOT / "results/per_class_evaluation_tanpa_smote/gradcam/gradcam_mask_overlap.csv"),
    "dengan SMOTE": (ROOT / "hasil_edgenext/20261123_140114/01_baseline/best_model.pt",
                     ROOT / "results/per_class_evaluation_smote/gradcam/gradcam_mask_overlap.csv"),
}
MASK_DIR = ROOT / "brisc2025-v6/brisc2025/segmentation_task/test/masks"
SIZE = 224
RIM_PX = 14      # lebar "tepi" kepala (piksel pada 224) yang dianggap tengkorak/kulit


def regions(view: Image.Image, tumor: np.ndarray) -> dict[str, np.ndarray]:
    gray = np.asarray(view.convert("L"), dtype=np.float32)
    head = ndi.binary_fill_holes(ndi.binary_opening(gray > 25, iterations=2))
    inner = ndi.binary_erosion(head, iterations=RIM_PX)
    near = ndi.binary_dilation(tumor, iterations=16)
    return {"tumor+sekitar": near,
            "otak (bagian dalam)": inner & ~near,
            "tepi tengkorak/kulit": head & ~inner & ~near,
            "latar luar kepala": ~head & ~near}


def main() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = []
    for name, (ckpt, csv) in RUNS.items():
        model, cfg, _c, _i = epc.load_checkpoint(ckpt, dev)
        tf = epc.make_eval_transform(SIZE)
        frame = pd.read_csv(csv)
        rows = []
        for _, r in frame.iterrows():
            with Image.open(r.image_path) as s:
                original = s.convert("RGB")
            m = MASK_DIR / f"{Path(r.image_path).stem}.png"
            with Image.open(m) as mm:
                tumor = epc.mask_to_model_view(original, mm, SIZE)
            cam, _l, _p = epc.compute_gradcam(model, original, tf, dev)
            reg = regions(epc.preprocess_brain_image(original, SIZE), tumor)
            total = cam.sum() + 1e-9
            row = {"run": name, "correct": bool(r.correct)}
            for k, v in reg.items():
                row[k] = float(cam[v].sum() / total)
                row["luas " + k] = float(v.mean())
            rows.append(row)
        out.append(pd.DataFrame(rows))
        print("selesai", name, len(rows))
    df = pd.concat(out)
    df.to_csv(ROOT / "results/smote/lokasi_perhatian_gradcam.csv", index=False)
    keys = ["tumor+sekitar", "otak (bagian dalam)", "tepi tengkorak/kulit", "latar luar kepala"]
    for sub, title in [(df, "SEMUA"), (df[df.correct], "PREDIKSI BENAR")]:
        print(f"\n{title}: persen massa Grad-CAM per daerah (median); [luas daerah, median]")
        g = sub.groupby("run")
        print((g[keys].median() * 100).round(1).to_string())
        print((g[["luas " + k for k in keys]].median() * 100).round(1).to_string())


if __name__ == "__main__":
    main()
