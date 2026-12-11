# Ringkasan hasil: segmentasi ginjal, tumor, kista (KiTS23, nnU-Net 3d_fullres)

_Dibuat otomatis oleh `code/6_evaluasi/ringkasan.py` (2026-12-12 05:08); jangan diedit manual._

## Istilah singkat

- **Dice**: kemiripan prediksi dengan ground truth (mask asli dari dokter), 0 = meleset total, 1 = sama persis. Di tabel ini Dice dihitung per CT lalu dirata-rata.
- **Region**: *ginjal+massa* = seluruh ginjal termasuk tumor dan kista; *massa* = tumor + kista; *tumor* = tumor saja.
- **Model 25%**: nnU-Net dilatih dengan 86 CT berlabel. **Model 100%**: dilatih dengan 342 CT berlabel (86 + 256). Keduanya 500 epoch.
- **Pseudo-label**: prediksi model 25% pada 256 CT yang diperlakukan sebagai *tanpa label*; dipakai sebagai label pengganti untuk melatih skenario 3a/3b.
- **Skor u**: tingkat keraguan model per CT (berapa banyak voxel dengan probabilitas 0,1–0,9), dihitung tanpa melihat ground truth. u kecil = model yakin.
- **TTA** (test-time augmentation): CT diprediksi 8 kali (asli + dibalik di tiap sumbu) lalu dirata-rata. *Nyala* untuk evaluasi resmi; *mati* untuk pseudo-label (8× lebih cepat, probabilitas murni untuk skor u).
- **73 CT val**: data uji yang sama untuk semua model; tidak pernah dipakai melatih model mana pun. Data test (74 CT) belum disentuh.

## Tabel utama: semua dibandingkan dengan ground truth

| # | Model | Diuji pada | n CT | TTA | Untuk apa | Dice ginjal+massa | Dice massa | Dice tumor | Rata-rata |
|---|---|---|---|---|---|---|---|---|---|
| 1 | **100%** (342 CT asli) | 73 CT val | 73 | nyala | batas atas | 0,961 | 0,814 | 0,767 | 0,847 |
| 2 | **25%** (86 CT asli) | 73 CT val | 73 | nyala | batas bawah | 0,961 | 0,809 | 0,751 | 0,840 |
| 3 | **3a-25%**: 86 asli + 256 pseudo-label | 73 CT val | 73 | nyala | eksperimen pseudo-label | 0,940 | 0,751 | 0,738 | 0,810 |
| 4 | **3b-25%**: 86 asli + 128 pseudo-label paling yakin | 73 CT val | 73 | nyala | eksperimen pseudo-label | 0,961 | 0,811 | 0,755 | 0,842 |
| 5 | 25% | 73 CT val | 73 | mati | cek skor u | 0,956 | 0,777 | 0,737 | 0,823 |
| 6 | 25% → **pseudo-label** | 256 CT (data latih 3a-25%) | 256 | mati | kualitas pseudo-label 3a-25% | 0,939 | 0,754 | 0,707 | 0,800 |
| 7 | 25% → pseudo-label | 128 CT u terkecil (data latih 3b-25%) | 128 | mati | kualitas pseudo-label 3b-25% | 0,972 | 0,872 | 0,826 | 0,890 |
| 8 | 25% → pseudo-label | 128 CT u terbesar (dibuang di 3b-25%) | 128 | mati | pembanding seleksi | 0,905 | 0,637 | 0,588 | 0,710 |
| 9 | **10%** (34 CT asli) | 73 CT val | 73 | nyala | batas bawah | 0,964 | 0,751 | 0,686 | 0,800 |
| 10 | **3a-10%**: 34 asli + 308 pseudo-label | 73 CT val | 73 | nyala | eksperimen pseudo-label | 0,936 | 0,692 | 0,669 | 0,766 |
| 11 | **3b-10%**: 34 asli + 154 pseudo-label paling yakin | 73 CT val | 73 | nyala | eksperimen pseudo-label | 0,963 | 0,787 | 0,739 | 0,830 |
| 12 | 10% | 73 CT val | 73 | mati | cek skor u | 0,962 | 0,734 | 0,678 | 0,792 |
| 13 | 10% → **pseudo-label** | 308 CT (data latih 3a-10%) | 308 | mati | kualitas pseudo-label 3a-10% | 0,938 | 0,688 | 0,622 | 0,749 |
| 14 | 10% → pseudo-label | 154 CT u terkecil (data latih 3b-10%) | 154 | mati | kualitas pseudo-label 3b-10% | 0,968 | 0,849 | 0,838 | 0,885 |
| 15 | 10% → pseudo-label | 154 CT u terbesar (dibuang di 3b-10%) | 154 | mati | pembanding seleksi | 0,908 | 0,526 | 0,407 | 0,614 |

Cara membaca:
- Baris dengan *73 CT val, TTA nyala* memakai data dan cara uji yang sama, jadi bisa dibandingkan langsung. Tujuan 3a/3b: melampaui baris batas bawah lengannya (25% atau 10%) dan mendekati baris 100%.
- Baris *pseudo-label* menunjukkan seberapa benar label pengganti yang dipakai untuk melatih 3a/3b (dibandingkan dengan mask asli CT itu; mask asli hanya dibuka untuk evaluasi ini, tidak untuk melatih atau memilih CT).
- Lengan 10%: 34 CT berlabel dipilih di dalam 86 CT lengan 25% (`splits/labeled_10.json`), pseudo-label dibuat oleh model 10% sendiri.

## 25% vs 100%: selisih per CT (73 CT val yang sama)

| Region | Dice 25% | Dice 100% | Selisih rata-rata (100% − 25%) | Median selisih | CT 100% lebih baik | CT 25% lebih baik |
|---|---|---|---|---|---|---|
| ginjal+massa | 0,9607 | 0,9606 | -0,0001 | -0,0005 | 26 | 47 |
| massa | 0,8093 | 0,8137 | 0,0044 | 0,0031 | 43 | 28 |
| tumor | 0,7513 | 0,7675 | 0,0162 | 0,0041 | 40 | 31 |

Celah 25% → 100% kecil (tumor ±0,016), jadi ruang perbaikan untuk metode semi-supervised di split ini juga kecil.

## Kualitas pseudo-label: sebaran Dice per CT (256 CT, model 25%, TTA mati)

| Region | Median | CT Dice ≥ 0,9 (bagus) | CT 0,5–0,9 (sedang) | CT < 0,5 (jelek) |
|---|---|---|---|---|
| ginjal+massa | 0,972 | 224 | 30 | 2 |
| massa | 0,840 | 76 | 150 | 30 |
| tumor | 0,823 | 64 | 142 | 50 |

Skor u sebagai penyaring: Spearman u vs Dice (massa+tumor)/2 = -0,788 di 256 CT dan -0,777 di 73 CT val (target rencana ≤ −0,3). CT tanpa prediksi tumor sama sekali: 3 dari 256 (otomatis dibuang di 3b). File per CT: `results/2_25persen/20261210-171347/pseudolabel/` (`dice_unlabeled.csv`, `u_unlabeled.csv`, `selected.json`).

## Detail run

| Skenario | Kode | Data latih | Status | Durasi | Epoch terbaik (EMA) | Detik/epoch | Folder | W&B |
|---|---|---|---|---|---|---|---|---|
| `1b_100persen_500ep` | S4 | 342 CT berlabel, 500 epoch (batas atas) | done (failed → done) | 3,79 jam | 496 (0,932) | 19,1 | `results/1b_100persen_500ep/20261210-234608/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/tgogn960 |
| `2_25persen` | S1 | 86 CT berlabel, 500 epoch (batas bawah; pembuat pseudo-label) | done | 3,25 jam | 492 (0,926) | 19,0 | `results/2_25persen/20261210-171347/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/ia89m2v1 |
| `3a_pseudolabel_semua` | S2 | 86 asli + 256 pseudo-label | done | 3,29 jam | 489 (0,930) | 19,0 | `results/3a_pseudolabel_semua/20261211-055718/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/2evyo1ri |
| `3b_pseudolabel_yakin` | S2+ | 86 asli + 128 pseudo-label paling yakin | done | 3,26 jam | 472 (0,931) | 19,0 | `results/3b_pseudolabel_yakin/20261211-091824/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/44lk5zu2 |
| `2_10persen` | S1-10 | 34 CT berlabel, 500 epoch (batas bawah lengan 10%; pembuat pseudo-label) | done | 3,27 jam | 482 (0,914) | 19,0 | `results/2_10persen/20261211-130838/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/5kjwyan4 |
| `3a_pseudolabel_semua_10` | S2-10 | 34 asli + 308 pseudo-label (model 10%) | done | 3,31 jam | 496 (0,928) | 19,0 | `results/3a_pseudolabel_semua_10/20261211-222753/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/wrabcgq3 |
| `3b_pseudolabel_yakin_10` | S2+-10 | 34 asli + 154 pseudo-label paling yakin (model 10%) | done | 3,26 jam | 489 (0,924) | 19,0 | `results/3b_pseudolabel_yakin_10/20261212-015209/` | https://forge.coreweave.com/wandb/jeremymattathiasmboe-ai-research/kits23-ssl/runs/h32hbvw7 |

Epoch terbaik = EMA pseudo-Dice tertinggi saat training (dihitung di patch; untuk 3a/3b sebagian patch val-nya ikut pseudo-label, jadi tidak setara antarskenario). Yang dievaluasi selalu `checkpoint_final`.

Catatan run:
- `1b_100persen_500ep`: 2 run (20261210-202852, 20261210-234608; status failed → done)

## Angka referensi luar (knowledge.md §4; split dan data berbeda, bukan perbandingan langsung)

| Referensi | ginjal+massa | massa | tumor |
|---|---|---|---|
| nnU-Net default, 5-fold CV, KiTS23, 100% label | 0,967 | 0,837 | 0,797 |
| Krenzer dkk. (preprint), 10% label, baseline nnU-Net | 0,942 | 0,727 | 0,674 |
| Perkiraan Cowork S4 (bukan hasil) | 0,95–0,96 | 0,78–0,84 | 0,73–0,80 |
