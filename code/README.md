# code/ — kode dan notebook pelatihan

Satu folder per skenario. Isi folder: notebook bernomor (`01_…`, `02_…`, dijalankan berurutan) dan file `.py` bila ada logika yang harus bisa di-import. Alasan dan rincian skenario: `../knowledge.md` §3. Versi nnU-Net: **2.8.1** (terbaru di PyPI, dicek 2026-11-29; `config.NNUNET_VERSION`).

## Folder, urutan, dan hasil

| Folder | Isi | Kode di dokumen 26–27 Nov | Folder hasil di `../results/` | Butuh lebih dulu | Status |
|---|---|---|---|---|---|
| `0_setup/` | isi `dataset/`, split, pilih 86 CT berlabel, bangun dataset nnU-Net, plan dan preprocess | – | – (keluaran: `../splits/`) | – | notebook 01–02 siap |
| `1_100persen/` | latih dengan 342 CT berlabel; 1000 dan 500 epoch | S4 | `1a_100persen_1000ep`, `1b_100persen_500ep` | 0 | notebook 01 siap |
| `2_25persen/` | latih dengan 86 CT berlabel, 500 epoch; pembuat pseudo-label dan sumber *plans* | S1 | `2_25persen` | 0 | notebook 01 siap |
| `3_pseudolabel/` | pseudo-label dari model 2: semua (3a) dan 50% paling yakin (3b) | S2, S2+ | `3a_pseudolabel_semua`, `3b_pseudolabel_yakin` | 2 | README saja |
| `4_meanteacher/` | Mean Teacher | S3 | `4_meanteacher` | 0, plans dari 2 | trainer siap, lulus smoke test |
| `5_cps/` | Cross Pseudo Supervision | – | `5_cps` | 0, plans dari 2 | trainer siap, lulus smoke test |
| `6_evaluasi/` | inferensi dan metrik semua skenario | – | membaca run final; menulis `_ringkasan/` | semua | notebook 01 siap |
| `common/` | modul bersama (di bawah) | – | – | – | siap, lulus uji mandiri |

Urutan kerja: 0 → 2 → 1 → 3 → 4 dan 5 → 6. Skenario S2-acak (kontrol) dikeluarkan dari rencana (2026-11-29).

## Cara menjalankan

**A. Di PC pengembang (sudah dikerjakan 2026-11-29).** `../dataset/` terisi dan `../splits/` ada (dibuat `python -m common.data build|stats|split`, atau `0_setup/01`). `splits/` itulah yang harus ikut dibawa ke PC training; `dataset/` di PC ini tidak perlu disalin.

**B. Siapkan server.**
1. Salin `1NEW/code/` dan `1NEW/splits/` ke PC training (bersebelahan, dalam satu folder `1NEW/`). `dataset/` tidak perlu disalin: dibangun di sana dari KiTS23 asli (langkah D).
2. **Isi path KiTS23** di `code/common/config.py` pada `KITS23_DIR` (ganti `ISI_PATH_KE/kits23/dataset`), atau set variabel lingkungan `KITS23_DIR`. Isinya folder yang berisi `case_00000/`, `case_00001/`, ... dan tiap `case_XXXXX/` berisi `imaging.nii.gz` + `segmentation.nii.gz`:
   ```
   kits23/
     dataset/              <- path ini
       case_00000/  imaging.nii.gz  segmentation.nii.gz
       case_00001/  ...
   ```
3. Python ≥ 3.10, PyTorch dengan CUDA, lalu `pip install nnunetv2==2.8.1 jupyter`.
4. Isi variabel lingkungan sebelum menjalankan Python/Jupyter (folder bebas, harus ada ruang besar):
   ```bash
   export nnUNet_raw=/data/nnunet/raw
   export nnUNet_preprocessed=/data/nnunet/preprocessed
   export nnUNet_results=/data/nnunet/results
   export PREDICTIONS_DIR=/data/nnunet/predictions   # opsional; default di samping nnUNet_results
   ```

**C. Smoke test (3–10 menit).** Memastikan semuanya benar-benar berjalan dengan nnU-Net di server, memakai data sintetis kecil di folder sementara (tidak menyentuh data asli):
```bash
cd code
python -m common.smoke_test        # harus berakhir dengan: SMOKE TEST LULUS
```
Sudah dijalankan di PC (Windows, CPU, Python 3.14, nnU-Net 2.8.1, torch 2.13 CPU) pada 2026-11-29 dan lulus; jalur GPU (autocast, GradScaler, `torch.compile`) hanya bisa terbukti di server, karena itu jalankan ulang di sana. Langkah yang diuji: dataset → split → dataset nnU-Net → plan dan preprocess → plans disalin → latih `2_25persen` dan `1b_100persen_500ep` → inferensi val dan unlabeled → dataset pseudo-label → latih `3a` → latih Mean Teacher dan CPS → inferensi dengan checkpoint teacher.

**D. Siapkan data (sekali).** Jalankan `0_setup/01_siapkan_data.ipynb` (atau `python -m common.data build 4` lalu `python -m common.data stats`) untuk mengisi `dataset/` dari `KITS23_DIR`; hardlink bila satu disk, kalau tidak disalin (±40 GB). Lalu jalankan semua sel `0_setup/02_split_dan_dataset_nnunet.ipynb`: membuat dataset 501, 502, 506, plan dan preprocess (plans dari 502 disalin ke yang lain), `splits_final.json`. Split yang sudah ada di `splits/` tidak dibuat ulang.

**E. Latih** (tiap skenario satu notebook, atau perintah di terminal; training berjam-jam, jalankan dengan `nohup`/`tmux`):

| Skenario | Notebook | Perintah |
|---|---|---|
| 25% label, 500 epoch | `2_25persen/01_latih.ipynb` | `python -m common.train 2_25persen` |
| 100% label, 500 epoch | `1_100persen/01_latih.ipynb` (`EPOCHS = 500`) | `python -m common.train 1b_100persen_500ep` |
| 100% label, 1000 epoch | `1_100persen/01_latih.ipynb` (`EPOCHS = 1000`) | `python -m common.train 1a_100persen_1000ep` |
| Mean Teacher | `4_meanteacher/` | `python -m common.install_trainers` lalu `python -m common.train 4_meanteacher` |
| CPS | `5_cps/` | `python -m common.install_trainers` lalu `python -m common.train 5_cps` |

Tambahkan `--dry-run` untuk melihat perintah nnU-Net tanpa menjalankan, `--resume` untuk melanjutkan training yang terputus (`--c` nnU-Net; membuat folder run baru). Kalau skenario itu sudah punya model, training ditolak (kode keluar 3) supaya model berjam-jam tidak tertimpa; pakai `--overwrite` hanya bila memang ingin melatih ulang dari nol. Untuk MT/CPS, training juga ditolak bila trainer terpasang di paket nnunetv2 berbeda dari file di `code/` (jalankan ulang `install_trainers`). Pantau: `tail -f results/<skenario>/<datetime>/stdout.log`. Saat training MT/CPS, hasilnya berisi `student_final.pth` (MT) atau `model_B_final.pth` (CPS).

**F. Inferensi** (`6_evaluasi/01_inferensi.ipynb` atau terminal):
```bash
python -m common.infer all val                         # semua skenario yang sudah punya run selesai
python -m common.infer 2_25persen unlabeled            # pseudo-label: TTA mati + probabilitas
python -m common.infer all test --allow-test           # SEKALI, evaluasi final
```

**G. Hasil.** Satu run = `results/<skenario>/<datetime>/` (`results/README.md`). Salin `results/` dari server kembali ke PC (misalnya `rsync -av server:/path/1NEW/results/ results/`). Pilih run terbaik per skenario dengan `runlog.mark_final(run)`.

## Modul `common/`

| File | Fungsi | Uji mandiri (dari `code/`) |
|---|---|---|
| `config.py` | semua angka, nama skenario, ID dataset, trainer, path | – |
| `data.py` | isi `dataset/`, statistik per CT, split, subset berlabel, dataset nnU-Net, input prediksi | `python -m common.data` |
| `train.py` | `python -m common.train <skenario>`: cek prasyarat, jalankan `nnUNetv2_train`, catat ke `results/` | `python -m common.train` |
| `infer.py` | `python -m common.infer <skenario\|all> <val\|test\|unlabeled>` | `python -m common.infer` |
| `runlog.py` | format folder run yang seragam, metrik per CT, penanda run final | `python -m common.runlog` |
| `install_trainers.py` | salin trainer Mean Teacher dan CPS ke paket nnunetv2 | – |
| `nnUNetTrainerSSLBase.py` | dasar trainer semi-supervised (loader berlabel + tanpa label, ramp-up bobot) | – |
| `smoke_test.py` | uji ujung-ke-ujung dengan nnU-Net sungguhan (langkah C) | `python -m common.smoke_test` |

## Arsitektur trainer semi-supervised (ringkas)

Model dasarnya sama dengan skenario lain: U-Net 3D hasil perencanaan nnU-Net (`3d_fullres`, plans dari dataset 25%), loss Dice + CE dengan deep supervision, region-based (ginjal+massa, massa, tumor). Bedanya hanya cara memakai CT tanpa label. Dua trainer memakai dasar yang sama (`nnUNetTrainerSSLBase`):

- **Loader ganda.** Dataset 506 berisi 86 CT berlabel dan 256 CT tanpa label (mask kosong); daftar mana yang berlabel dibaca dari `splits/labeled_25.json`. Tiap iterasi diambil satu batch berlabel dan satu batch tanpa label (masing-masing 2 patch, ukuran batch nnU-Net), digabung menjadi satu batch `[berlabel | tanpa label]`. Patch tanpa label tidak di-oversample ke foreground (maskenya kosong).
- **Bobot ramp-up.** Bobot loss semi-supervised w(t) naik dari 0 ke nilai maksimum selama 40% epoch pertama dengan kurva sigmoid `exp(−5 (1−t)²)`, supaya di awal model tidak belajar dari tebakan yang masih buruk.
- **Anggaran.** 500 epoch × 250 iterasi seperti skenario lain (bisa diubah untuk uji lewat `SSL_TRAINER_EPOCHS`, `SSL_TRAINER_ITERS`).

```
Mean Teacher (4_meanteacher)

 batch = [2 patch berlabel | 2 patch tanpa label]
   student(batch) ── keluaran patch berlabel ── Dice+CE vs label asli ─────────► L_sup
        │
        └─ keluaran patch tanpa label ── probabilitas ──┐
   teacher(patch tanpa label + noise kecil) ── probabilitas ─┴─ selisih kuadrat (MSE) ► L_kons
   L = L_sup + w(t)·L_kons,  w maks 0,1   → hanya student yang diperbarui gradien
   setelah tiap langkah:  teacher ← 0,99·teacher + 0,01·student   (rata-rata bergerak, EMA)
   hasil akhir = bobot teacher
```

```
CPS (5_cps)

 batch = [2 patch berlabel | 2 patch tanpa label]
   A(batch), B(batch)               A dan B: arsitektur sama, bobot awal acak berbeda, optimizer sendiri
   sup_A, sup_B : Dice+CE pada patch berlabel
   CPS_A : BCE( A(tanpa label), label keras dari B )      CPS_B : BCE( B(tanpa label), label keras dari A )
   L_A = sup_A + w(t)·CPS_A,   L_B = sup_B + w(t)·CPS_B,   w maks 0,5
   hasil akhir = model A (B disimpan di model_B_final.pth; pilihan A/B/gabungan belum diputuskan)
```

Perbedaan inti: Mean Teacher memakai **satu** jaringan yang dilatih plus salinan rata-ratanya (guru yang stabil); CPS melatih **dua** jaringan yang saling memberi label keras. CPS butuh sekitar 2× memori dan waktu, Mean Teacher sekitar 1,3–1,5× (perkiraan dokumen riset, belum diukur). Rincian per trainer: `4_meanteacher/README.md`, `5_cps/README.md`.

## Konvensi

1. Notebook = orkestrasi, penjelasan, grafik. File `.py` = logika yang dipakai ulang atau harus bisa di-import. Trainer nnU-Net dicari lewat nama kelas di paket `nnunetv2`, jadi trainer kustom disalin ke `nnunetv2/training/nnUNetTrainer/` (`python -m common.install_trainers`; ulangi setiap file trainer berubah).
2. Sel pertama tiap notebook (dijalankan dari folder notebook itu sendiri):
   ```python
   import sys; sys.path.insert(0, "..")
   from common import config, runlog
   ```
3. Tidak ada path, seed, atau jumlah CT yang ditulis di notebook; semua dari `common/config.py`. Variabel lingkungan `nnUNet_raw`, `nnUNet_preprocessed`, `nnUNet_results` (dan opsional `PREDICTIONS_DIR`) diisi sebelum Jupyter dijalankan.
4. Training berjam-jam dijalankan sebagai proses terpisah (`python -m common.train ...`) supaya tidak mati bersama kernel.
5. Split dan subset dibuat sekali dan hanya dibaca skenario lain.
6. Hanya artefak ringan masuk `results/`. Checkpoint `.pth`, data preprocess, dan prediksi mentah tetap di server; path-nya dicatat di `run.json`.
7. Data test hanya lewat `allow_test=True` / `--allow-test`, sekali, saat evaluasi final.
8. Simpan notebook dengan output ringan dan jalankan ulang dari atas (Restart & Run All) sebelum dianggap selesai.
