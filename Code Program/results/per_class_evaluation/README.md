# Evaluasi per kelas tumor otak

Evaluasi ini hanya melakukan inference menggunakan checkpoint yang sudah ada; tidak ada training atau perubahan arsitektur.

## Output
- Komputasi (otomatis dibersihkan saat run ulang): `E:\CNN(Tumor otak)\Code Program\results\per_class_evaluation`
- Gambar (diarsipkan berurutan, tidak terhapus): `E:\CNN(Tumor otak)\Code Program\results\per_class_evaluation\gambar\folder_5`
- Checkpoint yang dievaluasi: `E:\CNN(Tumor otak)\Code Program\hasil_edgenext\current\01_baseline\best_model.pt`

## Dataset, kelas, dan preprocessing
- Dataset: `E:\CNN(Tumor otak)\Code Program\brisc2025-v6\brisc2025\classification_task`
- Split evaluasi: folder `test` resmi, 1000 gambar (glioma: 254, meningioma: 306, no_tumor: 140, pituitary: 300)
- Kelas: glioma, meningioma, no_tumor, pituitary
- Preprocessing identik dengan `scripts/data_pipeline.py`: crop foreground otak, pad persegi, resize 224, grayscale percentile 1-99, convert RGB, dan ImageNet normalization.

## Hasil setiap kelas

| class | precision | recall_sensitivity | specificity | f1_score | support | roc_auc_ovr | pr_auc_ovr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glioma | 0.9500 | 0.9724 | 0.9826 | 0.9611 | 254 | 0.9973 | 0.9953 |
| meningioma | 0.9662 | 0.9346 | 0.9856 | 0.9502 | 306 | 0.9959 | 0.9821 |
| no_tumor | 0.9790 | 1.0000 | 0.9965 | 0.9894 | 140 | 1.0000 | 1.0000 |
| pituitary | 0.9834 | 0.9867 | 0.9929 | 0.9850 | 300 | 0.9989 | 0.9978 |

## Ringkasan keseluruhan
- Accuracy: 0.9690
- Macro F1-score: 0.9714
- Balanced accuracy: 0.9734
- MCC: 0.9578
- ROC-AUC OVR macro: 0.9980
- PR-AUC OVR macro: 0.9938
- Weighted F1-score: 0.9689
- Review threshold: 0.7661 (auto_from_metrics_test.json (validation_quantile_0.02))

## Kelas paling sulit
Berdasarkan gabungan recall, F1, dan specificity terendah, kelas paling sulit adalah **meningioma** (recall terendah: **meningioma** = 0.9346; F1 terendah: **meningioma** = 0.9502).

Pasangan tertukar terbanyak: **meningioma -> glioma** sebanyak **12** gambar.

## Integritas dan audit data leakage

Audit SHA-256 train-test dicatat di `data_leakage_audit.csv`: overlap mentah=7, overlap training efektif=0, baris train dihapus karena hash test=9, duplikat internal train=36, referensi training efektif=3177 baris. Patient/group columns pada manifest: `not_available`. Near-duplicate visual dicek menggunakan deskriptor citra otak ter-preprocess 48x48 (normal + horizontal flip, ambang >= 0.95).

## Uji kontrol resolusi seragam (subset test 512x512)

Evaluasi pada subset test dengan resolusi seragam 512x512 (tanpa bias resolusi 216x369/369x369; n=759):

| class | precision | recall_sensitivity | specificity | f1_score | support | roc_auc_ovr | pr_auc_ovr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| glioma | 0.9802 | 0.9763 | 0.9901 | 0.9782 | 253 | 0.9975 | 0.9970 |
| meningioma | 0.9521 | 0.9572 | 0.9843 | 0.9547 | 187 | 0.9960 | 0.9770 |
| no_tumor | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 23 | 1.0000 | 1.0000 |
| pituitary | 0.9865 | 0.9865 | 0.9914 | 0.9865 | 296 | 0.9989 | 0.9984 |

- Accuracy (512x512): 0.9763
- Macro F1 (512x512): 0.9798
- Balanced accuracy (512x512): 0.9800
- MCC (512x512): 0.9649
