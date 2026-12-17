# Audit Pipeline Penelitian EdgeNeXt

Run aktif: `E:\CNN(Tumor otak)\Code Program\hasil_edgenext\current`
Folder gambar terbaru: `E:\CNN(Tumor otak)\Code Program\hasil_edgenext\gambar\folder_3`

## Status

| Pemeriksaan | Status | Detail |
|---|---|---|
| Output utama & manifest leakage | PASS | Semua output utama tersedia |
| Verifikasi nol data leakage | PASS | status=PASS_ZERO_LEAKAGE, val->train max=0.9497165679931641, test->train max=0.9497477412223816 |
| Arsip gambar berurutan (gambar/folder_N) | PASS | Folder gambar terbaru: E:\CNN(Tumor otak)\Code Program\hasil_edgenext\gambar\folder_3 |
| Seed tersimpan di konfigurasi | PASS | config.json menyimpan random_seed |
| Prediksi dan metrik konsisten | PASS | 1000 prediksi; accuracy=0.969, macro_f1=0.971419964702279 |
