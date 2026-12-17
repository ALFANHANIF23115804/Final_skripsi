# BRISC2025 EdgeNeXt (Dataset Internal + SMOTE)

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
4. Jalankan cell secara berurutan (Cell 1 sampai Cell 17).
5. Output diatur otomatis oleh `scripts/run_manager.py`:
   - Hasil **komputasi** sebelumnya otomatis dihapus saat dijalankan ulang, dan hasil komputasi aktif ditulis ke `hasil_edgenext/current/`:

```
hasil_edgenext/
├── current/                       # otomatis bersih saat re-run
│   ├── 01_baseline/               # best_model.pt, metrics_test.json, predictions_test.csv, history.csv
│   ├── 02_analysis/               # model_summary.csv, experiment_config.json, overfitting_audit.csv, summary.txt
│   ├── smote_train/               # gambar sintetis SMOTE khusus data train asli
│   └── train_manifest.csv, val_manifest.csv, test_manifest.csv, leakage_assertions.json
└── gambar/                        # TIDAK PERNAH dihapus saat re-run
    ├── folder_1/                  # hasil gambar run 1
    ├── folder_2/                  # hasil gambar run 2
    └── ...
```

## Pembagian Data, SMOTE & Pencegahan Data Leakage

Seluruh proses ditangani secara terpusat di `scripts/data_pipeline.py`:
- Evaluasi menggunakan **dataset internal BRISC2025** saja (test resmi 1.000 gambar tidak diubah).
- Deduplikasi exact SHA-256 terhadap test set dan internal train.
- Penghapusan near-duplicate dan klaster transitif terhadap test berdasarkan deskriptor citra otak ter-preprocess 48x48 (normal + horizontal flip, ambang >= 0.95).
- Pembagian train/validation menggunakan `StratifiedGroupKFold` berbasis grup kemiripan visual (proksi pasien), diikuti asersi keras `assert_zero_leakage`.
- **SMOTE aktif (`USE_SMOTE = True`)** dan hanya diterapkan pada data train asli (`train_real_df`) setelah split, serta ditandai `already_preprocessed=True` agar tidak terjadi double-preprocessing.
