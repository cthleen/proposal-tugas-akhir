# Ringkasan hasil

Dibuat otomatis oleh `code/6_evaluasi/ringkasan.py` (2026-12-11 04:32). Jangan diedit manual.

Dice = Dice validasi nnU-Net di **73 CT val** (split `splits/split.json`, TTA nyala, `checkpoint_final`), region-based: ginjal+massa = label {1,2,3}, massa = {2,3}, tumor = {2}. Data test belum disentuh.

## Skenario

| Skenario | Kode | Data latih | Status | Durasi | Dice ginjal+massa | Dice massa | Dice tumor | Rata-rata | Epoch terbaik (EMA) | Detik/epoch (median) | Folder | W&B |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `1b_100persen_500ep` | S4 | 342 CT berlabel, 500 epoch (batas atas) | done (failed → done) | 3,79 jam | 0,9606 | 0,8137 | 0,7675 | 0,8473 | 496 (0,932) | 19,1 | `results/1b_100persen_500ep/20261210-234608/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/tgogn960 |
| `2_25persen` | S1 | 86 CT berlabel, 500 epoch (batas bawah; pembuat pseudo-label) | done | 3,25 jam | 0,9607 | 0,8093 | 0,7513 | 0,8404 | 492 (0,926) | 19,0 | `results/2_25persen/20261210-171347/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/ia89m2v1 |

Epoch terbaik = epoch dengan EMA pseudo-Dice tertinggi selama training (patch, bukan CT utuh); model yang dievaluasi tetap `checkpoint_final` (epoch terakhir).

## 25% vs 100% label (500 epoch), per CT di 73 CT val yang sama

| Region | Dice 25% | Dice 100% | Selisih rata-rata (100% − 25%) | Median selisih | CT 100% lebih baik | CT 25% lebih baik | n |
|---|---|---|---|---|---|---|---|
| ginjal+massa | 0,9607 | 0,9606 | -0,0001 | -0,0005 | 26 | 47 | 73 |
| massa | 0,8093 | 0,8137 | 0,0044 | 0,0031 | 43 | 28 | 73 |
| tumor | 0,7513 | 0,7675 | 0,0162 | 0,0041 | 40 | 31 | 73 |

## Pseudo-label dari model 25% (TTA mati)

Prediksi model `2_25persen` dibandingkan dengan mask asli KiTS23 (mask 256 CT tanpa label hanya dipakai untuk evaluasi ini, tidak untuk melatih atau memilih). Skor u = ketidakpastian (knowledge.md §3.5); Spearman negatif = skor u kecil ↔ Dice tinggi (harapan ρ ≤ −0,3).

| Bagian | n | Dice ginjal+massa | Dice massa | Dice tumor | Spearman u vs Dice (massa+tumor)/2 | p | F_T = 0 |
|---|---|---|---|---|---|---|---|
| val | 73 | 0,9558 | 0,7774 | 0,7366 | -0,777 | 6e-16 | 1 |
| unlabeled | 256 | 0,9385 | 0,7542 | 0,7071 | -0,788 | 2e-55 | 3 |

| 256 CT tanpa label | Dice ginjal+massa | Dice massa | Dice tumor |
|---|---|---|---|
| 128 terpilih (u terkecil, dipakai 3b) | 0,9720 | 0,8717 | 0,8263 |
| 128 terbuang | 0,9051 | 0,6366 | 0,5878 |

## Angka referensi (knowledge.md §4; split dan data berbeda, bukan perbandingan langsung)

| Referensi | ginjal+massa | massa | tumor |
|---|---|---|---|
| nnU-Net default, 5-fold CV, KiTS23, 100% label | 0,967 | 0,837 | 0,797 |
| Krenzer dkk. (preprint), 10% label, baseline nnU-Net | 0,942 | 0,727 | 0,674 |
| Perkiraan Cowork S4 (bukan hasil) | 0,95–0,96 | 0,78–0,84 | 0,73–0,80 |

## Keanehan per skenario

- `1b_100persen_500ep`: 2 run (20261210-202852, 20261210-234608; status failed → done)
- `2_25persen`: tidak ada NaN; satu run
