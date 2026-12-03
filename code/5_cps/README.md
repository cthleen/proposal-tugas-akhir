# 5_cps — Cross Pseudo Supervision

Tujuan: dua model dengan bobot awal berbeda saling mengajari pada CT tanpa label. Spesifikasi: `../../knowledge.md` §3.7. Data: dataset 506 (86 CT berlabel + 256 CT tanpa label + 73 val).

File: `nnUNetTrainerCPS.py` (trainer), dasar bersama `../common/nnUNetTrainerSSLBase.py`.

## Arsitektur singkat

```
 batch = [2 patch berlabel | 2 patch tanpa label]        (loader ganda, lihat ../README.md)

 A = nnU-Net (bobot awal acak #1, optimizer A)     B = nnU-Net (bobot awal acak #2, optimizer B)
 A(batch), B(batch)

 patch berlabel:      sup_A = Dice+CE(A, label asli)       sup_B = Dice+CE(B, label asli)
 patch tanpa label:   label keras  Y_B = [sigmoid(B) > 0,5]      Y_A = [sigmoid(A) > 0,5]
                      CPS_A = BCE(A, Y_B)                         CPS_B = BCE(B, Y_A)

 L_A = sup_A + w(t)·CPS_A      L_B = sup_B + w(t)·CPS_B      w(t) = 0,5 · exp(−5(1−t)²), t naik 0→1 selama 40% epoch pertama
 satu backward untuk L_A + L_B (grafik A dan B terpisah karena label keras dilepas dari gradien); A dan B diperbarui optimizer masing-masing
```

- A dan B arsitektur sama; B dibuat setelah A sehingga bobot awalnya acak berbeda. Bila bobot awal sama, tebakan keduanya sama dan tidak ada yang saling dikoreksi.
- Label keras dipakai (bukan probabilitas); pada training region-based berarti ambang 0,5 per region.
- **Hasil akhir = model A** (`checkpoint_final.pth`); B disimpan di `model_B_final.pth`. Model mana yang dievaluasi (A, B, atau gabungan) **belum diputuskan**. Kurva pseudo-Dice selama training berasal dari A.
- Resume (`--resume`): bobot B dan optimizer B tersimpan di `checkpoint_*.pth.b`.
- Hanya 1 GPU.

## Menjalankan

```bash
cd code
python -m common.install_trainers     # salin trainer ke paket nnunetv2 (ulangi bila file berubah)
python -m common.train 5_cps --dry-run
python -m common.train 5_cps
```

Prasyarat sama dengan Mean Teacher. Anggaran 500 epoch; memori dan waktu sekitar 2× `2_25persen` (perkiraan, belum diukur).

## Perlu diputuskan atau dicek

- Bobot maksimum 0,5 dan "naik pelan dari 0": dari catatan Cathleen ("berdasarkan paper 3D-CPS"); belum dicek ke paper (`../../paper/4_meanteacher_cps/HuangY2022_3D-CPS.pdf`). Lama ramp-up 40% epoch adalah usulan. Ubah di `cons_max` dan `ramp_fraction`.
- Model final: A, B, atau gabungan.

## Status

- [x] trainer ditulis · [x] smoke test lulus (CPU, nnU-Net 2.8.1, 2026-11-29; jalur GPU belum diuji) · [ ] latih dan evaluasi
