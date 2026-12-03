# 3_pseudolabel — S2 dan S2+

Tujuan: apakah CT tanpa label membantu bila diberi pseudo-label dari model `2_25persen`, dan apakah memilih CT yang diprediksi yakin lebih baik daripada memakai semuanya. Rumus dan alasan seleksi: `../../knowledge.md` §3.5. Kontrol S2-acak dikeluarkan dari rencana (2026-11-29).

| Varian | Data latih | Dataset | Hasil |
|---|---|---|---|
| S2 | 86 asli + 256 pseudo-label (semua) | 503 | `3a_pseudolabel_semua` |
| S2+ | 86 asli + 128 pseudo-label paling yakin | 504 | `3b_pseudolabel_yakin` |

Dilatih dari bobot acak dengan plans, trainer (`nnUNetTrainer_500epochs`), dan epoch yang sama dengan `2_25persen`.

## Notebook yang akan dibuat

1. `01_pseudolabel.ipynb` — prediksi 256 CT tanpa label lewat `common.infer` (`2_25persen`, bagian `unlabeled`: TTA mati, simpan probabilitas).
2. `02_skor_dan_seleksi.ipynb` — skor ketidakpastian u per CT, urutan, 128 teratas. Sebelum eksperimen: cek korelasi Spearman u vs Dice S1 di 73 CT val (harapan ρ ≤ −0,3).
3. `03_bangun_dataset.ipynb` — dataset 503 (semua) dan 504 (terpilih): `data.members("pl_semua"/"pl_yakin", …)` + `data.build_nnunet_dataset(…, pseudo_dir=…)`, plans disalin dari 502, `splits_final.json`.
4. `04_latih.ipynb` — latih 3a dan 3b dengan `python -m common.train`.
5. `05_kualitas_pseudolabel.ipynb` — setelah eksperimen: Dice pseudo-label vs mask tersembunyi (128 terpilih vs 128 terbuang).

## Perlu dicek saat implementasi

- Urutan region di file probabilitas (`regions_class_order`). File probabilitas besar (ratusan MB per CT): proses bertahap dan hapus setelah skor dihitung.
- Mask asli 256 CT hanya dibuka di langkah 5.

## Status

- [ ] 01 · [ ] 02 · [ ] 03 · [ ] 04 S2 · [ ] 04 S2+ · [ ] 05
