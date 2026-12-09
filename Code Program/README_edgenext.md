# BRISC2025 EdgeNeXt (Baseline)

Notebook penelitian:
- `notebooks/edgenext_brisc2025_classification.ipynb`

## Environment

- Python 3.10
- Antigravity IDE / VS Code
- Python extension
- Jupyter extension

## Menjalankan notebook

1. Buka folder `E:\CNN(Tumor otak)\Code Program`.
2. Pilih kernel Python 3.10 yang sudah memiliki library penelitian.
3. Buka notebook di folder `notebooks`.
4. Jalankan cell secara berurutan (Cell 1 sampai Cell 18).
5. Output diatur otomatis oleh `scripts/run_manager.py`:
   - Hasil **komputasi** sebelumnya otomatis dihapus saat dijalankan ulang, dan hasil komputasi aktif ditulis ke `hasil_edgenext/current/`:

```
hasil_edgenext/
├── current/                       # otomatis bersih saat re-run
│   ├── 01_baseline/               # best_model.pt, metrics_test.json, predictions_test.csv, history.csv
│   ├── 02_analysis/               # model_summary.csv, experiment_config.json, overfitting_audit.csv, summary.txt
│   ├── 03_external_mendeley_audit/
│   ├── smote_train/
│   └── train_manifest.csv, val_manifest.csv, test_manifest.csv, leakage_assertions.json
└── gambar/                        # TIDAK PERNAH dihapus saat re-run
    ├── folder_1/                  # hasil gambar run 1
    ├── folder_2/                  # hasil gambar run 2
    └── ...
```

## Pembagian Data & Pencegahan Data Leakage

Seluruh proses ditangani secara terpusat di `scripts/data_pipeline.py`:
- Dataset test resmi (1.000 gambar) tidak diubah.
- Deduplikasi exact SHA-256 terhadap test set dan internal train.
- Penghapusan near-duplicate dan klaster transitif terhadap test berdasarkan deskriptor citra otak ter-preprocess 48x48 (normal + horizontal flip, ambang >= 0.95).
- Pembagian train/validation menggunakan `StratifiedGroupKFold` berbasis grup kemiripan visual (proksi pasien), diikuti asersi keras `assert_zero_leakage`.
- SMOTE (bila aktif) hanya diterapkan pada data train asli (`train_real_df`) dan ditandai `already_preprocessed=True` agar tidak terjadi double-preprocessing.

## Dataset eksternal Mendeley

Dataset eksternal diambil dari [Multi-Class Brain Tumor MRI Dataset](https://data.mendeley.com/datasets/82mtzd8x72/1), DOI `10.17632/82mtzd8x72.1`, dan disimpan di:

`E:\CNN(Tumor otak)\Code Program\external_datasets\mendeley_82mtzd8x72_v1`

Audit dan persiapan dijalankan dengan:

```powershell
python scripts\prepare_mendeley_external.py `
  --external-root external_datasets\mendeley_82mtzd8x72_v1\raw `
  --brisc-manifest brisc2025-v6\brisc2025\manifest.csv `
  --output-dir hasil_edgenext\current\03_external_mendeley_audit
```

Script menghitung SHA-256, pHash, dan kemiripan visual 48x48 (normal + horizontal flip) terhadap BRISC2025 serta menolak evaluasi strict sebelum metadata T1-kontras dan patient/group ID diverifikasi.
