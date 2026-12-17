# Tabel eksperimen

Data: BRISC2025. Split: deduplikasi exact SHA-256 + near-duplicate prep 48x48 (normal + horizontal flip, >=0.95) + penghapusan klaster transitif test + 80/20 StratifiedGroupKFold (seed 42). SMOTE hanya pada data train asli.

| Run | SMOTE | Seed | Tahap | TTA | Akurasi | Macro F1 | Salah | Checkpoint | Folder output | Folder evaluasi |
|---|---|---|---|---|---|---|---|---|---|---|
| current | Ya | 42 | edgenext | Ya | 0.9690 | 0.9714 | 31 | `hasil_edgenext/current/01_baseline/best_model.pt` | `hasil_edgenext/current` | `-` |
| current | Ya | 42 | evaluasi per kelas | Ya | 0.9690 | 0.9714 | 31 | `hasil_edgenext/current/01_baseline/best_model.pt` | `hasil_edgenext/current` | `results/per_class_evaluation` |
