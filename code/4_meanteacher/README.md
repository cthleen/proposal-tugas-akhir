# 4_meanteacher — S3

Tujuan: apakah metode "online" (student–teacher, target diperbarui selama training) lebih baik daripada pseudo-label offline. Spesifikasi: `../../knowledge.md` §3.6. Data: dataset 506 (86 CT berlabel + 256 CT tanpa label + 73 val).

File: `nnUNetTrainerMeanTeacher.py` (trainer), dasar bersama `../common/nnUNetTrainerSSLBase.py`.

## Arsitektur singkat

```
 batch = [2 patch berlabel | 2 patch tanpa label]        (loader ganda, lihat ../README.md)

 student (nnU-Net biasa, deep supervision)
   ├─ keluaran patch berlabel ──── Dice+CE vs label asli ─────────────► L_sup
   └─ keluaran patch tanpa label ─ sigmoid ─┐
 teacher (salinan student, tanpa gradien, tanpa deep supervision)       ├─ MSE ─► L_kons
   input = patch tanpa label + noise clamp(N(0;0,1), ±0,2) ─ sigmoid ───┘

 L = L_sup + w(t)·L_kons          w(t) = 0,1 · exp(−5(1−t)²), t naik 0→1 selama 40% epoch pertama
 optimizer memperbarui student saja; setelah tiap langkah:
 teacher ← α·teacher + (1−α)·student,   α = min(1 − 1/(langkah+1), 0,99)
```

- Student dan teacher memakai arsitektur dan plans yang sama; teacher dibuat sebagai salinan student di awal.
- Konsistensi dihitung pada keluaran resolusi penuh, dengan sigmoid karena training region-based.
- Student dan teacher melihat patch yang sama dengan augmentasi spasial yang sama (augmentasi nnU-Net diterapkan sebelum batch); yang membedakan hanya noise kecil pada input teacher. Perturbasinya lebih lemah daripada Mean Teacher asli.
- **Hasil akhir = bobot teacher.** Di akhir training bobot teacher disalin ke network, jadi `checkpoint_final.pth` dan validasi akhir nnU-Net adalah teacher. Bobot student disimpan di `student_final.pth`. Kurva pseudo-Dice selama training dan `checkpoint_best.pth` berasal dari student.
- Resume (`--resume`): bobot teacher dan langkah EMA tersimpan di `checkpoint_*.pth.teacher`.
- Hanya 1 GPU (tidak mendukung DDP).

## Menjalankan

```bash
cd code
python -m common.install_trainers     # salin trainer ke paket nnunetv2 (ulangi bila file berubah)
python -m common.train 4_meanteacher --dry-run
python -m common.train 4_meanteacher
```

Prasyarat: `0_setup` selesai (dataset 506 diplan dan di-preprocess, `splits_final.json` ada) dan `splits/labeled_25.json` ada. Anggaran: 500 epoch; biaya diperkirakan 1,3–1,5× `2_25persen` (belum diukur).

## Perlu diputuskan atau dicek

- Nilai bobot maksimum 0,1 dan lama ramp-up 40% epoch: usulan (default SSL4MIS untuk bobot; lama ramp-up pilihan Claude). Ubah di atribut kelas `cons_max` dan `ramp_fraction`.
- Bobot teacher vs student sebagai model final: rencana memakai teacher; student tersedia untuk perbandingan.

## Status

- [x] trainer ditulis · [x] smoke test lulus (CPU, nnU-Net 2.8.1, 2026-11-29; jalur GPU belum diuji) · [ ] latih dan evaluasi
