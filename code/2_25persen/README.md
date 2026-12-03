# 2_25persen — batas bawah (S1)

Tujuan: model dengan label terbatas (86 CT berlabel), 500 epoch (`nnUNetTrainer_500epochs`). Juga (a) pembuat pseudo-label untuk `3_pseudolabel` dan (b) sumber *plans* nnU-Net untuk dataset lain.

Data: dataset 502 (86 train + 73 val). Hasil: `../../results/2_25persen/`.

## Notebook

1. `01_latih.ipynb` — cek prasyarat, luncurkan `python -m common.train 2_25persen`, pantau log.

Plan dan preprocess dataset 502 dikerjakan di `../0_setup/02_…`. Pseudo-label: `../6_evaluasi/01_inferensi.ipynb` (bagian `unlabeled`), lalu `../3_pseudolabel/`.

## Status

- [ ] latih
