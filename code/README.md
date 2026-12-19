# code/ — kode dan notebook pelatihan

Satu folder per skenario. Isi folder: notebook bernomor (`01_…`, `02_…`, dijalankan berurutan) dan file `.py` bila ada logika yang harus bisa di-import. Alasan dan rincian skenario: `../knowledge.md` §3. Versi nnU-Net: **2.8.1** (terbaru di PyPI, dicek 2026-11-29; `config.NNUNET_VERSION`).

## Folder, urutan, dan hasil

| Folder | Isi | Kode Skenario | Folder hasil di `../results/` | Butuh lebih dulu | Status |
|---|---|---|---|---|---|
| `0_setup/` | isi `dataset/`, split, subset berlabel, bangun dataset nnU-Net, plan dan preprocess | – | – (keluaran: `../splits/`) | – | notebook 01–02 siap |
| `1_100persen/` | latih dengan 342 CT berlabel; 1000 dan 500 epoch | `S-100 (1000ep)`, `S-100` | `1a_100persen_1000ep`, `1b_100persen_500ep` | 0 | siap |
| `2_25persen/` | latih supervised baseline (lengan 10% memakai `nnUNetTrainer_500epochs_STPP` penyimpan 3 checkpoint) | `S-10` (+ `2_25persen` lama) | `2_10persen` (+ `_s8760`, `_s432`) | 0 | trainer STPP siap |
| `3_pseudolabel/` | seleksi stabilitas checkpoint (`stplusplus.py`), kontrol acak `S-PLrand`, `S-PL`, dan `seed_10.py` | `S-PL`, `S-PLstab`, `S-PLrand` | `3a_pseudolabel_semua_10`, `3b_plstab_10`, `3c_pseudolabel_acak_10` (+ `_s8760`, `_s432`) | 2 (`S-10`) | skrip siap |
| `4_bcp/` | Bidirectional Copy-Paste 3D region-based (Bai dkk., CVPR 2023) | `S-BCP` | `4_bcp_10` (+ `_s8760`, `_s432`) | 0, `S-10` (pretrain wajib) & `pl_semua_10*` | trainer siap |
| `4_meanteacher/` | Mean Teacher klasik (ablation / lengan 25% lama) | `S-MT` / `S3` | `4_meanteacher` | 0, plans dari 2 | trainer siap |
| `5_admt/` | Alternate Diverse Teaching 3D region-based (Zhao dkk., ECCV 2024) | `S-AD-MT` | `5_admt_10` (+ `_s8760`, `_s432`) | 0, `pl_semua_10*` | trainer siap |
| `5_cps/` | 3D Cross Pseudo Supervision (Huang Y. dkk., 2022; Dice+BCE, ramp linear) | `S-CPS` | `6_cps_10` (+ `_s8760`, `_s432`) (+ `5_cps` lama) | 0, `pl_semua_10*` | trainer siap |
| `6_evaluasi/` | inferensi dan metrik semua skenario | – | membaca run final; menulis `_ringkasan/` | semua | notebook 01 siap |
| `common/` | modul bersama (`config`, `data`, `train`, `infer`, `runlog`, `install_trainers`, `nnUNetTrainerSSLBase`, `nnUNetTrainer_500epochs_STPP`, `nnUNetTrainer_500epochs_PLBalanced`, `prep_reuse`, `smoke_test`) | – | – | – | siap |

Urutan kerja lengan 10% (3 seed: `42`, `8760`, `432`): 0 → `1a`/`1b` → `2_10persen*` (`S-10` simpan 3 checkpoint) → `stplusplus.py` + `3a`/`3b`/`3c` → `4_bcp_10*`, `5_admt_10*`, `6_cps_10*` → `6_evaluasi`.

## Cara menjalankan

**A. Di PC pengembang (sudah dikerjakan 2026-11-29).** `../dataset/` terisi dan `../splits/` ada (dibuat `python -m common.data build|stats|split`, atau `0_setup/01`). `splits/` itulah yang harus ikut dibawa ke PC training; `dataset/` di PC ini tidak perlu disalin.

**B. Siapkan server.**
1. Salin `code/` dan `splits/` ke PC training (bersebelahan, dalam satu folder proyek). `dataset/` tidak perlu disalin: dibangun di sana dari KiTS23 asli (langkah D).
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

**E. Latih** (tiap skenario lewat perintah terminal; training berjam-jam, jalankan dengan `nohup`/`tmux`). Pasang trainer kustom sekali (ulangi jika file trainer diubah):
```bash
python -m common.install_trainers
```

| Skenario | Kode | Perintah (seed 42; tambahkan `_s8760` / `_s432` untuk seed lain) |
|---|---|---|
| 100% label, 1000 epoch | `S-100 (1000ep)` | `python -m common.train 1a_100persen_1000ep` |
| 100% label, 500 epoch | `S-100` | `python -m common.train 1b_100persen_500ep` |
| 10% label (34 CT), 3 ckpt ST++ | `S-10` | `python -m common.train 2_10persen` |
| Seleksi stabilitas & `S-PLrand` (offline) | `S-PLstab`, `S-PLrand` | `python 3_pseudolabel/stplusplus.py predict\|score\|dice\|select\|report --scenario 2_10persen` lalu `python 3_pseudolabel/seed_10.py build-stpp 42` |
| Offline Pseudo-Label (semua / stabil / acak, balanced 1:1) | `S-PL`, `S-PLstab`, `S-PLrand` | `python -m common.train 3a_pseudolabel_semua_10` / `3b_plstab_10` / `3c_pseudolabel_acak_10` |
| Siapkan dataset online (`pl_semua_10*`, panduan lokasi $M_{i3}$) | – | otomatis dibangun `seed_10.py build-stpp 42` (atau `python 3_pseudolabel/seed_10.py prepare-online 42`) |
| BCP 3D region-based (pretrain `S-10` wajib, otomatis dicari) | `S-BCP` | `python -m common.train 4_bcp_10` |
| AD-MT 3D region-based | `S-AD-MT` | `python -m common.train 5_admt_10` |
| 3D-CPS | `S-CPS` | `python -m common.train 6_cps_10` |

Tambahkan `--dry-run` untuk melihat perintah nnU-Net dan `SSL_LABELED_JSON` tanpa menjalankan, `--resume` untuk melanjutkan training yang terputus (`--c` nnU-Net; membuat folder run baru). Kalau skenario itu sudah punya model, training ditolak (kode keluar 3) supaya model berjam-jam tidak tertimpa; pakai `--overwrite` hanya bila memang ingin melatih ulang dari nol. Untuk trainer kustom (`STPP`, `PLBalanced`, `MT`, `BCP`, `AD-MT`, `CPS`), training juga ditolak bila trainer terpasang di paket nnunetv2 berbeda dari file di `code/` (jalankan ulang `install_trainers`). `SSL_LABELED_JSON` otomatis disesuaikan per skenario/seed oleh `config.child_env(scenario)`. Pantau: `tail -f results/<skenario>/<datetime>/stdout.log`. Model final (`checkpoint_final.pth`): **student** untuk `S-BCP` & `S-AD-MT`, **jaringan A** untuk `S-CPS`, **teacher** untuk `4_meanteacher`.

**F. Inferensi** (`6_evaluasi/01_inferensi.ipynb` atau terminal):
```bash
python -m common.infer all val                         # semua skenario yang sudah punya run selesai
python -m common.infer 2_25persen unlabeled            # pseudo-label: TTA mati + probabilitas
python -m common.infer all test --allow-test           # SEKALI, evaluasi final
```

**G. Hasil.** Satu run = `results/<skenario>/<datetime>/` (`results/README.md`). Salin `results/` dari server kembali ke PC (misalnya `rsync -av server:/path/proposal-tugas-akhir/results/ results/`). Pilih run terbaik per skenario dengan `runlog.mark_final(run)`.

## Modul `common/`

| File | Fungsi | Uji mandiri (dari `code/`) |
|---|---|---|
| `config.py` | semua angka, nama skenario, ID dataset, trainer, path | – |
| `data.py` | isi `dataset/`, statistik per CT, split, subset berlabel, dataset nnU-Net, input prediksi | `python -m common.data` |
| `train.py` | `python -m common.train <skenario>`: cek prasyarat, jalankan `nnUNetv2_train`, catat ke `results/` | `python -m common.train` |
| `infer.py` | `python -m common.infer <skenario\|all> <val\|test\|unlabeled>` | `python -m common.infer` |
| `runlog.py` | format folder run yang seragam, metrik per CT, penanda run final | `python -m common.runlog` |
| `install_trainers.py` | salin 7 file trainer kustom (`SSLBase`, `STPP`, `PLBalanced`, `MT`, `BCP`, `AD-MT`, `CPS`) ke paket nnunetv2 | – |
| `nnUNetTrainerSSLBase.py` | dasar trainer semi-supervised (loader berlabel + tanpa label anti-bocoran, ramp-up bobot, proyeksi hierarki bottom-up, loss Dice+BCE) | – |
| `nnUNetTrainer_500epochs_STPP.py` | trainer supervised 500 epoch penyimpan 3 checkpoint (`167`, `333`, `500`) untuk seleksi stabilitas | – |
| `nnUNetTrainer_500epochs_PLBalanced.py` | trainer supervised 500 epoch dengan sampling seimbang 1:1 (50% GT : 50% pseudo-label) | – |
| `smoke_test.py` | uji ujung-ke-ujung dengan nnU-Net sungguhan (langkah C) | `python -m common.smoke_test` |

## Arsitektur trainer semi-supervised (ringkas)

Model dasarnya sama dengan skenario lain: U-Net 3D hasil perencanaan nnU-Net (`3d_fullres`, plans dari dataset 25%), loss Dice + BCE dengan deep supervision, region-based (`ginjal+massa`, `massa`, `tumor`). Semua trainer online SSL (`BCP`, `AD-MT`, `CPS`, `Mean Teacher`) mewarisi `nnUNetTrainerSSLBase`:

- **Loader ganda dinamis + anti-kebocoran target.** Dataset `pl_semua_10*` menyediakan panduan lokasi foreground $M_{i3}$ (default deterministik nnU-Net: 1 dari 2 patch = 50% pada batch 2, seragam dengan `S-100`/`S-10`/offline); `_PairedLoader` membuang total `target` dari batch tanpa label dan seluruh trainer memverifikasi ukuran target saat runtime. Daftar berlabel dibaca dinamis dari `SSL_LABELED_JSON` (`labeled_10.json`, `labeled_10_s8760.json`, `labeled_10_s432.json`).
- **Bobot ramp-up & proyeksi hierarki.** Bobot loss semi-supervised `w(t)` naik selama 40% epoch pertama (sigmoid `exp(−5 (1−t)²)` pada BCP/AD-MT/MT, atau linear `0 -> 0.5` pada CPS). Semua pseudo-label biner (`> 0.5`) diproyeksikan bottom-up (`M |= T`, `KM |= M`).
- **Anggaran.** 500 epoch × 250 iterasi (bisa diubah untuk uji cepat lewat `SSL_TRAINER_EPOCHS`, `SSL_TRAINER_ITERS`, `SSL_TRAINER_VAL_ITERS`; `STPP_TRAINER_*`; dan `PLBAL_TRAINER_*`).

Ringkasan mekanisme tiap trainer:
- **S-BCP (`4_bcp/nnUNetTrainerBCP.py`, Bai dkk., CVPR 2023):** 1 student + 1 EMA teacher (`ema_decay=0.99`, warmup `min(1 - 1/(step+1), 0.99)`), **wajib** inisialisasi dari checkpoint `S-10` seed sama (`--pretrain-ckpt` / otomatis dari `2_10persen*`), augmentasi `tr_tf` seragam di labeled & unlabeled, mask 3D zero-centered ($\beta=2/3$), bidirectional copy-paste `X_in`/`X_out`, target campuran GT + teacher pseudo-label (proyeksi bottom-up), loss Dice+BCE region-based ($\alpha=0.5$); evaluasi akhir = **student** (`teacher_final.pth` ikut disimpan).
- **S-AD-MT (`5_admt/nnUNetTrainerADMT.py`, Zhao dkk., ECCV 2024):** 1 student + 2 EMA teachers (`teacher_1`, `teacher_2`, init berbeda, `ema_decay=0.99`), `weak_unlabeled_aug = True` (`weak_tf` hanya crop $128^3$ + mirror untuk hindari double augmentation), RPA ($T_{\max} = \max(1, \text{iters}//2)$, giliran $T_1$ = augmentasi intensitas kuat $A_1$, giliran $T_2$ = 3D CutMix $A_2$, hanya teacher aktif di-EMA update), CCM (entropi biner Shannon, ensemble $w_k=e^{-H_k}$, resolusi konflik pilih student jika $H_s < H_\psi$, proyeksi bottom-up + `conf_mask` konservatif `conf & ~changed`, $\tau=0.75$, loss Dice+BCE, $\lambda_u=2.0$ dengan ramp-up); evaluasi akhir = **student**.
- **S-CPS (`5_cps/nnUNetTrainerCPS.py`, Huang Y. dkk., 2022):** 2 jaringan A & B (init berbeda, optimizer terpisah), input `tr_tf` identik ke A & B (tanpa derau tambahan), `L_cps = L_cps^l + L_cps^u` (`Dice + BCE` dengan proyeksi bottom-up), ramp linear `0 -> 0.5` sampai epoch 200; evaluasi akhir = **jaringan A** (`model_B_final.pth` ikut disimpan).
- **Mean Teacher (`4_meanteacher/nnUNetTrainerMeanTeacher.py`):** baseline ablation 2017 (MSE konsistensi, evaluasi = teacher).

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
