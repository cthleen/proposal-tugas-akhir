# 6_evaluasi — inferensi, metrik, perbandingan

Tujuan: memprediksi dan menghitung metrik dengan cara yang sama untuk semua skenario, lalu membandingkannya. Metrik dan kriteria: `../../knowledge.md` §3.8.

## Notebook

1. `01_inferensi.ipynb` (siap) — `common/infer.py` untuk semua skenario dan bagian data: `val` (73 CT, TTA nyala), `test` (74 CT, sekali, `allow_test=True`), `unlabeled` (256 CT, TTA mati + probabilitas; hanya model `2_25persen`).
2. `02_metrik_per_kasus.ipynb` (belum ditulis) — prediksi vs label asli → satu baris per CT sesuai `runlog.PER_CASE_COLUMNS` (Dice dan NSD tiga kelas hierarkis, volume tumor dan kista, HD95) memakai kode evaluasi resmi KiTS23; lalu `runlog.save_metrics`.
3. `03_bandingkan_skenario.ipynb` (belum ditulis) — baca run `final` tiap skenario; tabel; gap closed; bootstrap per pasien (74 CT test); per ukuran tumor dan kista. Tulis ke `../../results/_ringkasan/`.

## Status

- [x] 01 · [ ] 02 · [ ] 03
