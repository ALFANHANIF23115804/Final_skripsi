# Analisis Kesalahan Pasangan Kelas EdgeNeXt

Run: `E:\CNN(Tumor otak)\Code Program\hasil_edgenext\current`

## Ringkasan hasil nyata

- Accuracy: `0.969`
- Macro F1: `0.971419964702279`
- Total kesalahan: `31` dari `1000` gambar

## Pasangan kelas yang tertukar

| Kelas sebenarnya | Prediksi | Jumlah | Confidence rata-rata |
|---|---|---:|---:|
| meningioma | glioma | 12 | 0.8385 |
| glioma | meningioma | 7 | 0.8151 |
| meningioma | pituitary | 5 | 0.8564 |
| meningioma | no_tumor | 3 | 0.9511 |
| pituitary | meningioma | 3 | 0.9685 |
| pituitary | glioma | 1 | 0.9120 |

## Artefak

- `misclassified_detailed.csv`: seluruh prediksi salah dengan confidence dan orientasi.
- `error_pairs_detailed.csv`: ringkasan error per pasangan kelas.
- `error_pairs_by_plane.csv`: error per pasangan dan orientasi.
- `error_confidence_bands.csv`: error berdasarkan rentang confidence.
