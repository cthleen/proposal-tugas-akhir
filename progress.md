# progress.md — kemajuan TA

Terakhir diperbarui: 2026-12-12.
Legenda: `[x]` selesai dan ada buktinya · `[ ]` belum · `[?]` belum diketahui, perlu konfirmasi Cathleen.
Rencana dan sumber: `knowledge.md`. Versi sederhana: `summary.md`.

## Posisi sekarang

Rencana (semi-supervised pada KiTS23) sudah tertulis dalam dokumen dan diagram (21–27 Nov). Kerangka proyek `1NEW` (`paper/`, `code/`, `results/`) sudah dibuat. Belum ada eksperimen. Persetujuan pembimbing belum tercatat. Naskah .docx ditunda.

## Checklist

### A. Keputusan dan persetujuan

- [x] Rencana skenario, detail teknis, metode seleksi pseudo-label, diagram (`../2410/new/`, 21–27 Nov)
- [x] Skenario terbaru dari Cathleen dipetakan ke kode S1–S4 dan ke folder `code/` dan `results/` (`knowledge.md` §3.4)
- [?] Pembimbing menyetujui arah baru? Status terakhir tercatat: "menunggu persetujuan" (21 Nov)
- [ ] Pilih paket: minimal / disarankan / lengkap
- [x] S2-acak dikeluarkan; hanya S2 (3a) dan S2+ (3b) (keputusan Cathleen, 2026-11-29)
- [ ] Putuskan peran Mean Teacher dan CPS (utama atau opsional)
- [x] RCC-AID: tidak ikut training/split; eksperimen KiTS23 saja; RCC-AID = uji eksternal opsional (keputusan Cathleen, 2026-11-29; `knowledge.md` §3.9b)
- [ ] Sepakati kriteria berhasil dengan pembimbing (usulan: gap closed ≥ 50% atau Dice tumor ≥ 95% dari S4)
- [ ] Tetapkan judul akhir
- [ ] Setujui penamaan folder skenario dan ID dataset nnU-Net 501–506 (usulan di `code/common/config.py`)
- [?] Status data RSUA (izin etik, ada mask atau hanya CT)
- [?] Tenggat TA

### B. Kerangka proyek

- [x] `paper/`: PDF per kelompok topik + `README.md` peta bacaan
- [x] `code/common/`: `config.py`, `data.py`, `train.py`, `infer.py`, `runlog.py`; uji mandiri lulus (`python -m common.<modul>`, 2026-11-29). Smoke test ujung-ke-ujung (`python -m common.smoke_test`, data sintetis, nnU-Net 2.8.1 sungguhan, CPU) **lulus 2026-11-29**: dataset → split → plan/preprocess → latih 2_25persen, 1b, 3a, Mean Teacher, CPS → inferensi val/unlabeled. Belum diuji: jalur GPU dan data asli
- [x] Notebook siap: `0_setup/01`, `0_setup/02`, `1_100persen/01_latih` (1000 dan 500 epoch), `2_25persen/01_latih` (500 epoch), `6_evaluasi/01_inferensi`
- [x] `results/`: format run seragam dan folder skenario (`results/README.md`)
- [x] `dataset/`: KiTS23 + RCC-AID jadi satu (RCC-AID direorientasi ke IPL); lihat `dataset/README.md` dan status build di bawah
- [x] Trainer Mean Teacher (`4_meanteacher/nnUNetTrainerMeanTeacher.py`) dan CPS (`5_cps/nnUNetTrainerCPS.py`) + dasar `common/nnUNetTrainerSSLBase.py`; lulus smoke test
- [ ] Notebook yang belum: `3_pseudolabel` (01–05), `6_evaluasi/02–03`
- [x] PC training (RTX 5090) siap: venv `~/venvs/kits` (Python 3.12, torch 2.11.0+cu128, nnunetv2 2.8.1), variabel lingkungan di `~/nnunet/env.sh`, smoke test GPU lulus (2026-12-10)

### C. Minggu 1: data dan pilot

- [x] KiTS23 lengkap di PC: 489 CT (39,2 GB) dan 489 file label
- [x] Cek data lokal: 489 CT semua punya tumor, 248 punya kista (189 dengan ≥1 mL)
- [x] `dataset/` terisi (631 CT: 489 KiTS23 + 142 RCC-AID, semua IPL) dan `case_stats.csv` (2026-11-29). KiTS23: 489 punya tumor, 248 berkista; RCC-AID: 142 bertumor, 41 berkista
- [x] `splits/split.json` (342/73/74, tanpa tumpang tindih) dan `splits/labeled_25.json` (86 berlabel, 256 tanpa). Persentase CT berkista: train 52,9%, val 41,1%, test 50,0%, berlabel 52,3%
- [x] Dataset nnU-Net 502 (159) dan 501 (415) + plan/preprocess + `splits_final.json` (2026-12-10; plans sama: patch 128³, batch 2) · [ ] 506
- [x] Benchmark RTX 5090 (`nnUNetTrainerBenchmark_5epochs`, 502): median 19,1 detik/epoch → 500 epoch ≈ 2,7 jam, 1000 epoch ≈ 5,3 jam (2026-12-10)
- [ ] Pilot S1: 500 vs 1000 epoch
- [ ] Pastikan kode evaluasi resmi KiTS23 berjalan

### D. Minggu 2–4: skenario inti

- [x] `2_25persen` (S1, 500 epoch) · [x] `1b_100persen_500ep` · [ ] `1a_100persen_1000ep` (S4) — hasil di `results/README.md`
- [x] Prediksi pseudo-label 256 CT (25%) dan 308 CT (10%); skor u; cek Spearman di val (ρ = −0,78 / −0,84)
- [x] `3a_pseudolabel_semua` (S2) · [x] `3b_pseudolabel_yakin` (S2+) · [x] lengan 10%: `2_10persen`, `3a_pseudolabel_semua_10`, `3b_pseudolabel_yakin_10` — hasil di `results/README.md`

### E. Minggu 5–6: opsional

- [ ] `4_meanteacher` (trainer kustom; batas minggu 6)
- [ ] `5_cps` (trainer kustom)

### F. Minggu 7–10

- [ ] Evaluasi semua skenario di test (sekali), bootstrap, gap closed (`6_evaluasi`)
- [ ] Analisis kualitas pseudo-label, per ukuran tumor, kista
- [ ] (Opsional) uji eksternal RSUA (anotasi sedikit: laporkan per kasus)
- [ ] (Opsional) uji eksternal RCC-AID: unduh `metadata.csv` (patient_id), cek protokol anotasi, tambah split `external` di `infer.py`, bootstrap per pasien
- [ ] Draft naskah .docx (ditunda; `knowledge.md` §8)
- [ ] Penelusuran literatur sistematis 2023–2026 untuk Bab II (klaim "belum ada studi" harus dibuktikan)

## Verifikasi yang masih harus dilakukan (angka dari dokumen Cowork; PDF-nya kini ada di `paper/`)

1. nnU-Net Revisited, tabel runtime KiTS fold 0: 8,88 / 11,39 / 35,28 jam; SegResNet 39,72 jam (suppl. Tabel 2; PDF suppl. belum terunduh)
2. ST++ Tabel 8: seleksi per gambar vs per piksel vs tanpa seleksi
3. FLARE22: seleksi stabilitas ≈ +0,004 Dice, ambang > 0,1, rasio data ≈ 40:1; 3D-CPS +0,017
4. LiTS 10% label: 33,7 → 35,8 (Mean Teacher) dan 35,0 (CPS) di IPA-CP
5. npj Digital Medicine 2025: Mean Teacher hanya marginal pada tumor hati
6. 3D-CPS: apakah λ naik 0 → 0,5? model mana yang dievaluasi? benar tidak ada kode publik?
7. SSL4MIS `train_mean_teacher_3D.py`: bobot konsistensi 0 → 0,1, EMA 0,99, noise clamp(N(0; 0,1), −0,2; 0,2)
8. Skor referensi KiTS23 (nnU-Net 5-fold 0,967 / 0,837 / 0,797; juara 0,835 / 0,723; peringkat 5 0,807 / 0,691) dan angka Krenzer (preprint)
9. Toleransi NSD resmi KiTS23
10. Estimasi waktu A6000 (ukur)

Sudah diverifikasi pada data Cathleen (2026-11-28): 489 CT, 489 dengan tumor, 248 dengan kista.

## Log

- **2026-12-12 (preprocess hemat disk untuk seed 10%)** Disk server hampir penuh dan nnUNetv2_preprocess butuh ±25 GB per seed. `code/common/prep_reuse.py` (dipanggil `seed_10.py`): gambar dan label asli di-hardlink dari preprocessed Dataset501 (`config.PREP_REUSE_SOURCE`); label pseudo-label dibuat ulang lewat `DefaultPreprocessor.run_case` nnU-Net dengan normalisasi dan resample gambar dilewati; bbox/shape/properti dicek terhadap pkl 501. Uji mandiri di CPU dengan data sintetis dan preprocess nnU-Net asli sebagai pembanding: seg, class_locations, pkl identik. Wajib sebelum dipakai: `seed_10.py verify-reuse 509` di server (154 CT pseudo-label + 107 CT GT vs hasil nnUNetv2_preprocess).
- **2026-12-12 (rencana pengulangan lengan 10%)** Bootstrap per pasien (73 CT val, 10.000 kali) dari Dice per CT: 3b-10% − 10% = +0,036 massa [+0,011; +0,066], +0,053 tumor [+0,017; +0,094]; 3b-25% − 25% = +0,002 [−0,016; +0,018] rata-rata. Diputuskan sebelum training: ulang lengan 10% dengan subset seed 8760 dan 432 (seed 42 = run lama; cadangan 4215), hanya baseline 10% dan 3b. Kode: `config.SEEDS_10`, dataset 510–513, `splits/labeled_10_s8760.json` dan `labeled_10_s432.json` (34 CT, 18 berkista, nested di 86), `code/3_pseudolabel/seed_10.py`. Diuji di CPU: seed 42 tereproduksi persis, uji mandiri `common.data`/`common.train` lulus, dry-run 510–513 benar; belum dijalankan di GPU. Repo: main hanya kode, hasil run di branch `results`.
- **2026-12-11 s.d. 12-12 (pseudo-label, lengan 25% dan 10%)** Model 25% memprediksi 256 CT tanpa label (TTA mati); dibanding mask asli: Dice 0,939 / 0,754 / 0,707 (ginjal+massa / massa / tumor); skor u berkorelasi kuat dengan Dice (Spearman −0,79; val −0,78). 3a-25% (86 + 256 pseudo) = 0,940 / 0,751 / 0,738, lebih buruk dari 25% (ginjal −0,020, p < 0,01); 3b-25% (86 + 128 paling yakin) = 0,961 / 0,811 / 0,755, setara 25%. Karena celah 25%→100% hanya +0,016 tumor (p = 0,50), bimbingan memutuskan lengan 10%: 34 CT dipilih di dalam 86 (`splits/labeled_10.json`, nested, stratifikasi sama; file split lama tidak diubah). Hasil 73 CT val: 10% = 0,964 / 0,751 / 0,686 (celah ke 100%: massa +0,063, tumor +0,082, keduanya p < 0,01). Pseudo-label model 10% (308 CT): 0,938 / 0,688 / 0,622; 154 terpilih (u terkecil) 0,968 / 0,849 / 0,838 vs terbuang 0,908 / 0,526 / 0,407; Spearman −0,85. 3a-10% (34 + 308 pseudo) = 0,937 / 0,692 / 0,669, lebih buruk dari 10% (ginjal −0,028, massa −0,059, p < 0,001). **3b-10% (34 + 154 paling yakin) = 0,963 / 0,787 / 0,739: naik dari 10% (massa +0,036, tumor +0,053, p = 0,003) dan menutup 58% (massa) / 65% (tumor) celah 10%→100%; tidak berbeda signifikan dari 25% (tumor p = 0,32).** Kesimpulan sementara (fold 0, val): pseudo-label tanpa seleksi merugikan di kedua lengan; seleksi skor u menjadi pembeda. Belum: test, NSD/HD95, Mean Teacher/CPS. Disk: preprocess 503/504 dan cache uv/pip dihapus atas persetujuan (2026-12-11).
- **2026-12-10 s.d. 12-11 (training pertama di PC RTX 5090)** Lingkungan disiapkan (venv Python 3.12, torch 2.11.0+cu128 dengan sm_120, nnunetv2 2.8.1, torchvision build cu128), data KiTS23 diverifikasi (489 CT, tumor 489, kista 248, IPL), smoke test GPU lulus. Dataset 502 dan 501 dibangun dan di-preprocess; preprocess 501 kena OOM tiga kali pada `kits23_00223` (556 juta voxel setelah resample, worker ±28 GB) dan selesai setelah swap ditambah 16 GB dan dijalankan di luar pengawasan systemd-oomd (`~/nnunet/preprocess_resume.py`, kasus yang sama dengan 502 di-hardlink; isi terbukti identik). Benchmark 19,1 detik/epoch. `2_25persen` (86 CT, 500 epoch, 3,25 jam) dan `1b_100persen_500ep` (342 CT, 500 epoch; validasi akhir sempat gagal karena `gt_segmentations` 501 tidak dibuat, diulang dengan `--resume`) selesai tanpa NaN. Dice validasi nnU-Net (73 CT val, ginjal+massa / massa / tumor): 25% = 0,9607 / 0,8093 / 0,7513; 100% = 0,9606 / 0,8137 / 0,7675. Celah 100% − 25% per CT kecil: −0,0001 / +0,0044 / +0,0162. Dibanding `knowledge.md` §4 (nnU-Net 5-fold 100% label 0,967 / 0,837 / 0,797; split berbeda) keduanya sedikit di bawah, dan 1b masuk rentang perkiraan Cowork untuk S4. Akibat untuk rencana: ruang perbaikan semi-supervised di split ini kecil (terutama tumor, ±0,016), sehingga perlu dipertimbangkan bersama pembimbing (mis. pakai 1000 epoch, subset label lebih kecil, atau metrik per CT/NSD). W&B: project `kits23-ssl` (entity `jeremymattathiasmboe-ai-research`). Lanjut: pseudo-label 256 CT dan training 3a/3b (`~/nnunet/chain_pl.sh`).
- **2026-12-01 (layout KiTS23 di PC training)** Data di PC training berbentuk asli KiTS23: `kits23/dataset/case_XXXXX/{imaging,segmentation}.nii.gz`. `data.build_dataset_folder` kini membaca bentuk itu dari `config.KITS23_DIR` (placeholder `ISI_PATH_KE/kits23/dataset`, atau variabel lingkungan `KITS23_DIR`; pesan galat jelas bila belum diisi). RCC-AID opsional lewat `config.RCCAID_DIR`. `dataset/` tidak perlu disalin ke PC training; cukup `code/` dan `splits/`, lalu `0_setup/01` membangun `dataset/` dari KiTS23 asli. ID kasus tidak berubah (`kits23_00000`…), jadi `splits/` tetap berlaku. Uji mandiri `common.data` lulus dengan layout baru; smoke test penuh belum diulang (RAM PC rendah).

- **2026-11-29 (review kode)** Review semua skenario dan logging. Perbaikan: (1) `common.train` menolak melatih ulang skenario yang sudah punya model kecuali `--overwrite` (nnU-Net tanpa `--c` menimpa checkpoint); (2) untuk MT/CPS, training ditolak bila trainer terpasang di paket nnunetv2 berbeda dari `code/` atau `labeled_25.json` tidak ada; (3) dataset nnU-Net selalu dibangun ulang dari nol (pseudo-label lama/CT yang tidak lagi terpilih tidak tertinggal); (4) `infer --run <lama>` memberi peringatan karena bobot milik training terakhir; (5) deskripsi MT/CPS di `config.py` diperbarui. Uji mandiri 4 modul lulus. Smoke test ulang lulus sampai 3a (termasuk cek baru); dihentikan Claude Code saat training Mean Teacher karena RAM PC hampir habis (bukan galat kode). File trainer MT/CPS tidak berubah sejak smoke test lulus penuh sebelumnya. Folder sementara dan trainer smoke dihapus; `results/` bersih.
- **2026-11-29 (RCC-AID)** Diskusi peran RCC-AID dan RSUA. Keputusan Cathleen: eksperimen tetap KiTS23 saja; RCC-AID dicatat sebagai uji eksternal opsional. Ditolak: RCC-AID sebagai data latih tambahan dan replikasi pipeline penuh di RCC-AID (test terlalu kecil, butuh patient_id, waktu). Kode tidak berubah (`config.SOURCES` sudah `("kits23",)`).
- **2026-11-29 (smoke test)** Smoke test menemukan dan memperbaiki 3 masalah: `preprocess` butuh `dataset.json` di folder preprocessed (kini `data.copy_dataset_json`), Windows mengabaikan PATH baru untuk subprocess (kini `config.resolve`), dan `nnUNet_n_proc_DA=0` merusak planning. Ditulis trainer Mean Teacher dan CPS, `install_trainers.py`, README cara menjalankan, `dataset/penjelasan.md`.

- **2026-11-29 (lanjutan)** Ditulis `data.py`, `train.py`, `infer.py` dan lima notebook; `results/` disesuaikan (`1a/1b`, tanpa 3c). Probe data: KiTS23 seragam (IPL, label 0–3); RCC-AID campur (140 LPS, 1 RAS, 1 LSA, irisan median 5 mm, label 0–3) sehingga direorientasi di `dataset/`. Cathleen memindahkan folder lama ke `archived/`.

- **2026-11-29** Fokus `1NEW` dipersempit ke rencana baru (isi lama dibuang dari `knowledge.md`, `progress.md`, `summary.md`). Dibuat `paper/` (unduhan PDF + peta bacaan), `code/` (kerangka + `common/`), `results/` (format run seragam).
- **2026-11-28** Cathleen menempel skenario baru (Baseline, Pseudolabel, Mean Teacher, CPS) dan membuat `1NEW`. Dokumen Cowork di `2410/new/` dibaca; data KiTS23 lokal dicek.
- **2026-11-27** (Cowork) seleksi pseudo-label per CT (S2+, S2-acak), presentasi, diagram.
- **2026-11-26** (Cowork) rencana Plan A–F, detail teknis.
- **2026-11-21 s.d. 11-22** (Cowork) laporan perubahan arah dan diagram awal.

## Langkah berikutnya (usulan)

1. Konfirmasi ke pembimbing: arah baru, paket skenario, peran Mean Teacher dan CPS, kriteria berhasil.
2. Kerjakan `code/0_setup` (cek data, split, subset 86, dataset nnU-Net).
3. Benchmark A6000 dan pilot epoch.
4. Verifikasi angka yang paling menentukan (butir 1–3 dan 6) langsung dari PDF di `paper/`.
