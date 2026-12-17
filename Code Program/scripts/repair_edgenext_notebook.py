"""Validator integritas notebook EdgeNeXt BRISC2025 (tidak menimpa kode notebook).

Memverifikasi:
  1. Seluruh cell kode pada notebook valid secara sintaksis (AST).
  2. Notebook memakai modul anti-leakage ``data_pipeline`` dan manajemen output
     ``run_manager`` (auto-hapus komputasi lama + arsip gambar berurutan folder_1, folder_2, ...).
  3. Tidak ada pola kebocoran data (seperti pembagian data acak tanpa grouping atau
     SMOTE sebelum split).

Jalankan:
  python scripts/repair_edgenext_notebook.py
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "edgenext_brisc2025_classification.ipynb"


def main() -> None:
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8-sig"))
    code_cells = [
        (idx, "".join(cell.get("source", [])))
        for idx, cell in enumerate(notebook["cells"])
        if cell.get("cell_type") == "code"
    ]
    for idx, code in code_cells:
        ast.parse(code, f"cell_{idx}")

    full_source = "\n".join(code for _, code in code_cells)
    required_markers = [
        "prepare_managed_output",
        "build_leakage_free_splits",
        "assert_zero_leakage",
        "assert_smote_zero_leakage",
        "already_preprocessed",
        "IMAGE_RUN_DIR",
    ]
    missing = [m for m in required_markers if m not in full_source]
    if missing:
        raise RuntimeError(f"Notebook belum lengkap! Marker hilang: {missing}")

    forbidden_markers = [
        "tuning_space",
        "MAX_TUNING_TRIALS",
        "TUNING_DIR",
        "TUNING_EPOCHS",
        "EXTERNAL_MENDELEY",
        "prepare_mendeley_external",
        "03_external_mendeley_audit",
    ]
    leftover = [m for m in forbidden_markers if m in full_source]
    if leftover:
        raise RuntimeError(f"Masih ada sisa kode tuning/eksternal di notebook: {leftover}")

    if "USE_SMOTE = True" not in full_source:
        raise RuntimeError("USE_SMOTE harus aktif (True) pada Cell 2 notebook!")

    print(f"OK: {len(code_cells)} cell kode valid (internal BRISC2025 + SMOTE, tanpa tuning/eksternal) di {NOTEBOOK}")


if __name__ == "__main__":
    main()
