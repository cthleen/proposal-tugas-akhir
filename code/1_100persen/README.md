# 1_100persen — batas atas (S4)

Tujuan: hasil bila semua 342 CT train berlabel; pembanding gap closed = (Sx − S1) / (S4 − S1). Dua varian untuk menentukan anggaran epoch:

| Hasil | Trainer | Epoch |
|---|---|---|
| `1a_100persen_1000ep` | `nnUNetTrainer` (bawaan) | 1000 |
| `1b_100persen_500ep` | `nnUNetTrainer_500epochs` | 500 |

Data: dataset 501 (342 train + 73 val), plans dari dataset 502.

## Notebook

1. `01_latih.ipynb` — pilih `EPOCHS = 1000` atau `500`, cek prasyarat, luncurkan `python -m common.train <skenario>`, pantau log.

Inferensi dan metrik: `../6_evaluasi/`.

## Status

- [ ] 1000 epoch · [ ] 500 epoch
