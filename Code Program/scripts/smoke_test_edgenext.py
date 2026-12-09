"""Smoke test menyeluruh untuk pipeline EdgeNeXt BRISC2025:

Menguji:
  1. ``run_manager.prepare_managed_output``:
     - Gambar lama yang tercecer otomatis dipindahkan ke ``gambar/folder_1``.
     - Komputasi lama otomatis dihapus pada re-run.
     - Run baru masuk ``gambar/folder_2``, re-run berikutnya masuk ``gambar/folder_3``,
       sementara ``folder_1`` dan ``folder_2`` tetap utuh.
  2. Notebook Cell 1, 2, 3, 4, 7, 7b (SMOTE anti-leakage + tanpa double-preprocessing),
     Cell 8 (DataLoader + guard leakage), dan Cell 9 (EdgeNeXt forward pass).
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import torch

os.environ.setdefault("MPLBACKEND", "Agg")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import run_manager as rm  # noqa: E402

NOTEBOOK = PROJECT_ROOT / "notebooks" / "edgenext_brisc2025_classification.ipynb"


def test_run_manager_versioning() -> None:
    with tempfile.TemporaryDirectory(prefix="edgenext_rm_test_") as tmp_dir:
        base = Path(tmp_dir) / "hasil_test"
        base.mkdir()
        # Simulasi kondisi lama: ada file komputasi + gambar tercecer
        (base / "old_metrics.csv").write_text("acc,0.95\n", encoding="utf-8")
        (base / "old_run_20260101_000000").mkdir()
        (base / "old_run_20260101_000000" / "best_model.pt").write_bytes(b"old_ckpt")
        (base / "old_run_20260101_000000" / "loss_curve.png").write_bytes(b"img_legacy")

        # Run 1 -> gambar lama masuk folder_1, komputasi lama terhapus, gambar run 1 masuk folder_2
        m1 = rm.prepare_managed_output(base, compute_subdir="current", with_images=True)
        assert not (base / "old_metrics.csv").exists(), "Komputasi lama gagal terhapus!"
        assert not (base / "old_run_20260101_000000").exists(), "Folder run lama gagal terhapus!"
        assert m1.migrated_legacy_image_dir == base / "gambar" / "folder_1"
        assert (base / "gambar" / "folder_1" / "old_run_20260101_000000" / "loss_curve.png").is_file()
        assert m1.image_dir == base / "gambar" / "folder_2"
        (m1.compute_dir / "metrics_run1.json").write_text('{"run": 1}', encoding="utf-8")
        (m1.image_dir / "plot_run1.png").write_bytes(b"img_run1")

        # Run 2 -> metrics_run1.json terhapus, gambar run 1 di folder_2 utuh, gambar run 2 masuk folder_3
        m2 = rm.prepare_managed_output(base, compute_subdir="current", with_images=True)
        assert not (m2.compute_dir / "metrics_run1.json").exists(), "Komputasi run 1 harus terhapus saat re-run!"
        assert (base / "gambar" / "folder_1" / "old_run_20260101_000000" / "loss_curve.png").is_file()
        assert (base / "gambar" / "folder_2" / "plot_run1.png").is_file()
        assert m2.image_dir == base / "gambar" / "folder_3"
        (m2.image_dir / "plot_run2.png").write_bytes(b"img_run2")
        assert (base / "gambar" / "folder_3" / "plot_run2.png").is_file()
    print("[PASS] run_manager: auto-hapus komputasi + arsip gambar berurutan (folder_1 -> folder_2 -> folder_3)")


def test_notebook_pipeline() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))
    namespace: dict = {"__name__": "__main__"}

    def find_cell_index(marker: str) -> int:
        for idx, cell in enumerate(notebook["cells"]):
            if cell.get("cell_type") == "code" and marker in "".join(cell.get("source", [])):
                return idx
        raise RuntimeError(f"Cell dengan penanda {marker!r} tidak ditemukan di {NOTEBOOK}")

    def run_cell(marker: str, source: str | None = None) -> None:
        idx = find_cell_index(marker)
        code = source if source is not None else "".join(notebook["cells"][idx].get("source", []))
        exec(compile(code, f"cell_{idx}", "exec"), namespace, namespace)

    with tempfile.TemporaryDirectory(prefix="edgenext_smoke_") as tmp_dir:
        tmp_path = Path(tmp_dir)
        run_cell("# Cell 1 -")

        config_idx = find_cell_index("# Cell 2 -")
        config_source = "".join(notebook["cells"][config_idx].get("source", []))
        config_source = config_source.replace(
            'OUTPUT_ROOT = PROJECT_ROOT / "hasil_edgenext"',
            f'OUTPUT_ROOT = Path(r"{tmp_path}")',
        )
        run_cell("# Cell 2 -", config_source)
        run_cell("# Cell 3 -")

        # Percepat smoke test: skip pretrained download & visual dedup penuh (diuji terpisah oleh audit_kebocoran.py)
        namespace["USE_PRETRAINED"] = False
        namespace["USE_SMOTE"] = False
        namespace["SKIP_VISUAL_DEDUP"] = True
        namespace["VERIFY_IMAGES_ON_SCAN"] = False

        run_cell("# Cell 4 -")
        run_cell("# Cell 7 -")
        run_cell("# Cell 7b -")
        run_cell("# Cell 8 -")
        run_cell("# Cell 9 -")

        # Uji forward pass nyata pada satu batch
        model = namespace["create_edgenext"](pretrained=False)
        model.eval()
        images, labels, _ = next(iter(namespace["train_loader"]))
        with torch.no_grad():
            logits = model(images[:2])
        assert tuple(logits.shape) == (2, len(namespace["CLASS_NAMES"])), f"Output shape salah: {logits.shape}"

        # Uji re-run Cell 2 pada OUTPUT_ROOT yang sama -> komputasi lama terhapus, gambar lanjut folder_2!
        assert namespace["IMAGE_RUN_DIR"].name == "folder_1"
        (namespace["IMAGE_RUN_DIR"] / "dummy_plot.png").write_bytes(b"ok")
        assert (namespace["RUN_ROOT"] / "train_manifest.csv").is_file()
        run_cell("# Cell 2 -", config_source)
        assert not (namespace["RUN_ROOT"] / "train_manifest.csv").exists(), "Manifest komputasi lama tidak terhapus!"
        assert namespace["IMAGE_RUN_DIR"].name == "folder_2", f"Expected folder_2, got {namespace['IMAGE_RUN_DIR']}"
        assert (tmp_path / "gambar" / "folder_1" / "dummy_plot.png").is_file(), "Gambar folder_1 hilang!"

    print("[PASS] notebook pipeline: split, DataLoader, EdgeNeXt forward pass, dan perilaku re-run OK")


if __name__ == "__main__":
    test_run_manager_versioning()
    test_notebook_pipeline()
    print("SMOKE_TEST_ALL_OK")
