# knowledge.md — memori kerja Claude untuk TA Cathleen (rencana baru)

Fungsi: pusat pengetahuan proyek untuk Claude: rencana, angka, sumber paper, struktur folder. Baca file ini lebih dulu di setiap sesi baru, lalu `progress.md`.
Versi sederhana untuk manusia: `summary.md`. Folder `1NEW` hanya memuat rencana baru (semi-supervised pada KiTS23).
Terakhir diperbarui: 2026-11-29.

Label status:

- **[lokal]** dicek Claude langsung pada file atau data Cathleen.
- **[Cowork]** dikutip dari dokumen di `../2410/new/` (hasil riset sesi Cowork). Sumber primernya belum dibuka ulang, jadi anggap belum terverifikasi.
- **[paste]** dari teks "Scenario" yang Cathleen tempel pada 2026-11-28.
- **[usulan]** belum diputuskan atau disetujui. **[belum diukur]** hanya estimasi.

---

## 0. Aturan kerja

- Jawab dalam bahasa Indonesia, kata sederhana, satu langkah per jawaban. Angka yang diukur di data Cathleen lebih dipercaya daripada saran umum. Tandai yang belum diverifikasi.
- Klaim yang belum dibuktikan (oleh datanya atau sumber yang sudah dicek) ditulis sebagai hipotesis ("diduga", "dapat", "diuji"), bukan fakta. Dia harus bisa mempertahankan setiap kalimat di depan penguji.
- Jangan baca atau grep file `.env*`, `.token`, `.env.upload` di root proyek (rahasia). Tanya dulu bila tugas butuh itu.
- Tanya dulu bila maksud ambigu atau ada aksi destruktif. Verifikasi hasil edit atau perintah sebelum bilang selesai.
- Pertanyaan konseptual ("saya bingung") → entri ringkas bernomor (maksimal 6 poin) ke `../question.md`.
- Setiap ada keputusan, hasil, atau sumber baru: perbarui `knowledge.md`, `progress.md`, `summary.md`.

## 1. Konteks

- Cathleen Gracia, NRP 5025231018, S1 Teknik Informatika ITS. Pembimbing: Dini Adni Navastara, S.Kom., M.Sc. Template buku: EF234702.
- Melatih nnU-Net sendiri di server 1× NVIDIA RTX A6000 (48 GB) dan menjalankan perintah upload/transfer sendiri. Server tidak bisa diakses dari sesi Claude Code.
- Belum diketahui: tenggat TA, persetujuan pembimbing atas arah baru, status izin etik data RSUA, batas jumlah run di server.

## 2. Struktur folder `1NEW`

| Path | Isi | Status |
|---|---|---|
| `knowledge.md`, `progress.md`, `summary.md` | memori Claude, kemajuan, ringkasan untuk manusia | aktif |
| `paper/` | PDF paper (per kelompok topik) dan `README.md` sebagai peta bacaan | aktif |
| `code/` | satu folder per skenario (`0_setup` … `6_evaluasi`) dan `common/` (`config.py`, `data.py`, `train.py`, `infer.py`, `runlog.py`, `install_trainers.py`, `smoke_test.py`, `nnUNetTrainerSSLBase.py`; lulus uji mandiri dan smoke test CPS 2026-11-29); notebook siap untuk `0_setup`, `1_100persen`, `2_25persen`, `6_evaluasi/01`; trainer MT dan CPS siap; lihat `code/README.md` (cara menjalankan, arsitektur) | sebagian siap |
| `results/` | `results/<skenario>/<YYYYMMDD-HHMMSS>/` dengan isi file yang sama untuk semua skenario; lihat `results/README.md` | kerangka siap |
| `dataset/` | KiTS23 + RCC-AID jadi satu: `image/`, `segmentation/` (nama file sama: `kits23_00000`, `rccaid_001`), `manifest.csv`, `case_stats.csv`; lihat `dataset/README.md` | dibuat 2026-11-29 |
| `splits/` | `split.json` (342/73/74) dan `labeled_25.json` (86 berlabel, 256 tanpa label); dibuat `code/common/data.py split` | lihat `progress.md` |
| naskah .docx | ditunda (lihat §9) | belum dibuat |

Sumber rencana: `../2410/new/` (dokumen dan diagram sesi Cowork). Data mentah asli: `../archived/KiTS23`, `../archived/RCC-AID` (folder lama dipindah Cathleen ke `archived/` pada 2026-11-28).

## 3. Rencana saat ini (per 2026-11-29)

Status: usulan arah baru. Persetujuan pembimbing belum tercatat.

### 3.1 Judul dan pertanyaan penelitian

Judul (belum final):

- (b) Perbandingan Pseudo-Labeling dan Mean Teacher untuk Segmentasi 3D Tumor dan Kista Ginjal pada CT dengan Label Terbatas. [Cowork]
- (c) Evaluasi Metode Semi-Supervised untuk Segmentasi 3D dan Estimasi Volume Tumor serta Kista Ginjal pada CT KiTS23. [Cowork]
- Catatan Claude: paste 28 Nov menambah CPS yang belum ada di judul mana pun. Transfer learning pernah ada di judul 21 Nov tetapi sudah keluar dari rencana.

Rumusan masalah [Cowork]:

1. Seberapa dekat nnU-Net dengan 25% label terhadap nnU-Net dengan 100% label (ginjal, massa, tumor, kista)?
2. Apakah pseudo-labeling (disederhanakan dari pemenang FLARE22) menutup sebagian selisih itu?
3. Apakah penyaringan pseudo-label (keyakinan per CT) memberi tambahan manfaat, terutama untuk lesi kecil dan kista? Apakah Mean Teacher/CPS memberi hasil berbeda dari pseudo-label?

### 3.2 Data dan split

- KiTS23 public train: 489 CT. Label 1 ginjal, 2 tumor, 3 kista. Lisensi CC BY-NC-SA 4.0. Test resmi 110 kasus, labelnya tidak publik. [Cowork]
- **[lokal, 2026-11-28]** dari tabel volume per ginjal turunan label KiTS23 (`../archived/qc_visual/ginjal_status_lesi.csv`; tumor/kista identik dengan label asli di 25/25 sampel): 489 kasus; semuanya punya tumor; 248 punya kista (189 punya ≥1 mL); volume tumor per kasus median 32,3 mL (min 0,2; maks 2.590,8). `dataset/case_stats.csv` (dihitung dari label di `dataset/segmentation`) akan menggantikan angka ini.
- **[lokal, 2026-11-29]** `../archived/KiTS23`: 489 CT (39,2 GB) dan 489 label, semuanya orientasi IPL, label 0–3, ukuran gambar dan label sama. `../archived/RCC-AID`: 142 CT (6,2 GB) dan 142 label asli di `annotations/` (label 0–3; kista di 41), orientasi campur (140 LPS, 1 RAS, 1 LSA), irisan median 5 mm (maks 10 mm). Karena itu `dataset/` menyamakan RCC-AID ke IPL; KiTS23 di-hardlink (tanpa duplikasi ruang). Makna label RCC-AID dianggap sama dengan KiTS23 (belum diverifikasi ke dokumentasinya).
- **[lokal, 2026-11-29]** `dataset/case_stats.csv` (dari label di `dataset/segmentation`): KiTS23 489 CT, 489 bertumor, 248 berkista; RCC-AID 142 CT, 142 bertumor, 41 berkista. Split `splits/split.json` (seed 42): berkista train 52,9%, val 41,1%, test 50,0%; 86 CT berlabel 52,3% (stratifikasi kista × tercile volume tumor).
- Eksperimen memakai **KiTS23 saja** (`config.SOURCES`), keputusan Cathleen 2026-11-29. RCC-AID hanya uji eksternal opsional (§3.9b).
- Split per pasien, seed tetap, 70/15/15: **342 train / 73 val / 74 test**. Test hanya dipakai sekali di akhir. 1 fold saja (`splits_final.json` buatan sendiri); ketidakpastian lewat bootstrap per pasien. [Cowork]
- Simulasi label terbatas: dari 342 train, **86 CT (25%) berlabel**, dipilih stratifikasi (ada/tidaknya kista dan ukuran tumor). **256 CT** dianggap tanpa label; mask aslinya disimpan terpisah, hanya untuk mengukur kualitas pseudo-label, tidak pernah masuk training. [Cowork]

### 3.3 Model dan pelatihan [Cowork]

- nnU-Net v2, `3d_fullres`, satu arsitektur untuk semua skenario. Training region-based mengikuti kelas hierarkis KiTS23: ginjal+massa, massa (tumor+kista), tumor. Loss Dice + CE.
- *Plans* sama untuk semua skenario (sumber: `2_25persen`), supaya arsitektur dan preprocessing identik.
- nnU-Net v2.8.1 (terbaru di PyPI, dicek 2026-11-29). Trainer bawaan: `nnUNetTrainer` = 1000 epoch, `nnUNetTrainer_500epochs` = 500 epoch (keduanya dicek ada di 2.8.1).
- Epoch: batas atas (100% label) dilatih dengan 1000 dan 500 epoch; skenario lain 500 epoch. Aturan memilih 500 epoch sebagai anggaran bersama: selisih Dice tumor dan massa antara 500 dan 1000 epoch di 100% label < 1 poin (usulan; sebelumnya pilot direncanakan di S1).
- TTA: nyala untuk evaluasi akhir, mati (`--disable_tta`) saat membuat pseudo-label.
- MONAI SegResNet dibuang: di nnU-Net Revisited, Auto3DSeg SegResNet butuh 39,72 GPU-jam (≈4,5× nnU-Net 8,88) dengan Dice KiTS 83,73 vs 86,25.

### 3.4 Skenario

| Folder (code dan results) | Kode di dokumen 26–27 Nov | Data latih | Cara | Status | Padanan di paste |
|---|---|---|---|---|---|
| `2_25persen` | S1 | 86 berlabel | Baseline label terbatas, 500 epoch; juga pembuat pseudo-label | Inti | "train dengan 25% label asli" |
| `1a_100persen_1000ep`, `1b_100persen_500ep` | S4 | 342 berlabel | Batas atas, 1000 dan 500 epoch | Inti | "full label asli" |
| `3a_pseudolabel_semua` | S2 | 86 asli + 256 pseudo-label dari S1 | Latih ulang dari bobot acak | Inti | "jalur satu" |
| `3b_pseudolabel_yakin` | S2+ | 86 asli + 128 pseudo-label paling yakin | Seleksi per CT (§3.5) | Disarankan | "jalur dua" |
| `4_meanteacher` | S3 | 86 berlabel + 256 tanpa label | Student–teacher EMA (§3.6) | Opsional (Plan D) | "Mean Teacher" |
| `5_cps` | – | 86 berlabel + 256 tanpa label | Dua model saling mengajari (§3.7) | Opsional (Plan D) | "CPS" |

Keputusan Cathleen 2026-11-29: kontrol **S2-acak dikeluarkan**; hanya S2 (3a) dan S2+ (3b). Akibatnya kenaikan S2+ atas S2 tidak bisa dipisahkan dari efek jumlah data (128 vs 256 pseudo-label); tulis sebagai keterbatasan.

Keputusan Cathleen 2026-12-12 (sebelum training, setelah melihat hasil val lengan 10%): **lengan 10% diulang dengan 3 subset label** (seed subset 42 = run lama, 8760 dan 432 baru; diundi `secrets.randbelow(10000)`, cadangan 4215). Per seed: 34 CT dipilih ulang di dalam 86 CT 25% (stratifikasi sama; irisan dengan seed 42: 11 dan 14 CT), baseline `2_10persen_s<seed>`, pseudo-label dan skor u dari model itu, `3b_pseudolabel_yakin_10_s<seed>` (154 paling yakin). 3a tidak diulang. Dataset 510–513, `splits/labeled_10_s<seed>.json`, kode `code/3_pseudolabel/seed_10.py`. Alasan: klaim "seleksi membantu saat label sedikit" harus berlaku untuk subset lain, bukan hanya 34 CT seed 42; subset baru juga memuat variasi training ulang. Laporan: selisih 3b − 10% per seed (CI bootstrap per pasien) dan rata-rata ± rentang, tanpa uji-p antar seed. Keterbatasan: subset diambil dari 86 CT yang sama sehingga saling beririsan. Kontrol acak (S2-acak) dan Mean Teacher/CPS 10% belum diputuskan.

Paket [Cowork, disesuaikan]: minimal = S1, S2, S4; disarankan = S1, S2, S2+, S4; lengkap = disarankan + Mean Teacher/CPS. Plan lain di dokumen 26 Nov: C = kurva fraksi label (10%, 50%) dan pengulangan 3 subset 25%; E = hemat komputasi; F = uji eksternal data primer.

### 3.5 Seleksi pseudo-label per CT (S2+) [Cowork, `metode-seleksi-pseudolabel.md`, 27 Nov]

- Prediksi S1 pada 256 CT dengan `--save_probabilities --disable_tta`. Tiap CT menghasilkan tiga peta probabilitas sigmoid: p_KM (ginjal+massa), p_M (massa), p_T (tumor). Urutan region dicek di `regions_class_order`.
- Untuk region r: U_r = jumlah voxel dengan 0,1 < p_r < 0,9; F_r = jumlah voxel dengan p_r ≥ 0,5; u_r = U_r / F_r. Skor CT: **u = (u_M + u_T) / 2**. Skor kecil = S1 yakin.
- Aturan KiTS23: semua kasus punya tumor, jadi bila F_T = 0 (S1 tidak memprediksi tumor), CT diberi skor terburuk. Memakai pengetahuan dataset, bukan label CT, jadi bukan kebocoran.
- Urutkan dari paling yakin, ambil 50% teratas (128 CT). Ambang 0,1/0,9 dan 50% ditetapkan sebelum eksperimen, tidak di-tuning.
- Cek skor sebelum eksperimen, di 73 CT val: korelasi Spearman u vs Dice S1 sebenarnya; harapan ρ ≤ −0,3. Bila lemah, skor mungkin tidak lebih baik dari acak (tetap dilaporkan).
- Setelah eksperimen: bandingkan Dice pseudo-label 128 CT terpilih vs 128 terbuang, dan korelasi skor dengan Dice pseudo-label.
- Tanpa kontrol acak (dikeluarkan 2026-11-29), perbedaan S2+ vs S2 mencampur efek seleksi dan jumlah pseudo-label; analisis kualitas pseudo-label (terpilih vs terbuang) menjadi bukti utama bahwa seleksi bekerja.
- Opsional S2++ (gaya ST++): setelah S2+, prediksi ulang 128 CT yang dibuang dan latih lagi dengan semuanya; hanya bila S2+ > S2 dan waktu ada.
- Alasan per CT, bukan per voxel: ST++ (CVPR 2022, Tabel 8; mIoU pada 1/16, 1/8, 1/4 label): tanpa seleksi 71,6 / 73,3 / 75,0; per piksel 71,3 / 73,5–73,8 / 74,7–74,9; per gambar 72,6 / 74,4 / 75,4. FLARE22 juga memilih per CT (skor ketidakstabilan > 0,1 dibuang).
- Dibuang pada 27 Nov: seleksi per voxel (ignore label), pembersihan anatomi, augmentasi DA5.
- Alternatif skor: entropi rata-rata di area lesi; stabilitas antar checkpoint (versi asli ST++, butuh 3× inferensi).
- Teknis: file probabilitas besar (ratusan MB per CT) → proses bertahap dan hapus setelah skor dihitung.

### 3.6 Mean Teacher (S3) [Cowork, `detail-teknis-pseudolabel-meanteacher.md`; [paste]]

- Dua jaringan arsitektur sama (nnU-Net 3d_fullres, plans S1): **student** dilatih dengan gradien; **teacher** salinan student, tanpa gradien.
- Tiap iterasi: 2 patch berlabel (dari 86 CT) dan 2 patch tanpa label (dari 256 CT). [dokumen dan paste sepakat]
- L_sup: Dice + CE (deep supervision) pada patch berlabel.
- L_kons: patch tanpa label masuk student dan teacher; input teacher diberi noise kecil `clamp(N(0; 0,1), −0,2; 0,2)`; MSE antara probabilitas student dan teacher (sigmoid karena region-based) pada output resolusi penuh.
- Total: L_sup + w(t) × L_kons. Di dokumen w naik dengan kurva sigmoid dari 0 ke 0,1 (default SSL4MIS); paste hanya menulis "w".
- Update teacher setelah optimizer step: θ_teacher ← 0,99 × θ_teacher + 0,01 × θ_student.
- Prediksi akhir dari bobot teacher; laporkan student juga bila sempat.
- Implementasi **[lokal, ditulis dan lulus smoke test 2026-11-29]**: `code/4_meanteacher/nnUNetTrainerMeanTeacher.py` + `code/common/nnUNetTrainerSSLBase.py` (loader berlabel + tanpa label digabung per iterasi; ramp-up `exp(−5(1−t)²)` selama 40% epoch pertama; bobot teacher disalin ke network di akhir training sehingga `checkpoint_final.pth` = teacher). Lama ramp-up 40% adalah pilihan Claude, bukan dari dokumen. Arsitektur: `code/README.md`.
- Biaya [belum diukur]: ≈1,3–1,5× waktu S1 per run (±9–13 jam untuk 500 epoch); VRAM jauh di bawah 48 GB; implementasi 1–2 minggu (150–300 baris).
- Ekspektasi realistis: pada tumor CT kecil, Mean Teacher sering hanya menaikkan Dice 1–2 poin (LiTS 10% label: 33,7 → 35,8 menurut Jin dkk.); pada tumor hati, perbaikannya marginal (npj Digital Medicine 2025).
- Risiko: augmentasi spasial nnU-Net diterapkan sebelum batch, jadi student dan teacher melihat patch dengan augmentasi spasial yang sama; hanya noise yang membedakan (perturbasi lebih lemah daripada Mean Teacher asli).
- Varian bila perlu: UA-MT (ketidakpastian teacher), BCP (copy-paste).

### 3.7 Cross Pseudo Supervision (CPS)

- [paste] Dua jaringan A dan B dengan bobot awal berbeda (agar tebakan berbeda dan bisa saling mengoreksi). Tiap iterasi 4 patch (2 berlabel, 2 tanpa label). Patch berlabel: loss supervised biasa. Patch tanpa label: A dan B memprediksi; masing-masing memakai prediksi (label keras) lawannya sebagai ground truth. Loss_A = sup_A + λ × CPS(A terhadap tebakan B); Loss_B simetris. λ naik pelan dari 0 ke 0,5 "berdasarkan paper 3D-CPS". **Nilai 0,5 belum diverifikasi; tidak ada di dokumen Cowork.**
- [Cowork, Plan D] CPS (Chen dkk., CVPR 2021; 3D-CPS di FLARE22, +0,017 Dice) ≈2× waktu S1 per run dan 2× VRAM. Pernah dijalankan di nnU-Net dan CT perut. Kekurangan: kode 3D-CPS tidak ditemukan; pseudo-label awal berisik. SSL4MIS punya `train_cross_pseudo_supervision_3D.py` (logika CPS ≈25 baris, harus dipindah ke `train_step` nnU-Net).
- Implementasi **[lokal, lulus smoke test 2026-11-29]**: `code/5_cps/nnUNetTrainerCPS.py` (A dan B dengan optimizer sendiri, satu backward, label keras BCE untuk region-based; model final = A, B di `model_B_final.pth`).
- Belum ditetapkan: model mana yang dipakai untuk evaluasi (A, B, atau gabungan).

### 3.8 Evaluasi [Cowork]

- Metrik utama (kode evaluasi resmi KiTS23): Dice dan Surface Dice (NSD) untuk tiga kelas hierarkis (ginjal+massa, massa, tumor); galat volume tumor (mL) di grid CT asli. Volume (mL) = jumlah voxel × sx × sy × sz / 1000.
- Sekunder: HD95; Dice kista hanya pada kasus berkista; jumlah kista palsu pada kasus tanpa kista; Dice pseudo-label terhadap mask tersembunyi; analisis per ukuran tumor (≤4, 4–7, >7 cm).
- Perbandingan: S2 vs S1, S2+ vs S1, S2+ vs S2, semua vs S4; 100% label 1000 vs 500 epoch. Interval kepercayaan 95% dengan bootstrap per pasien (74 CT test).
- **Gap closed** = (Sx − S1) / (S4 − S1). Contoh fiktif: S1 = 70, S4 = 80, S2 = 76 → menutup 60% selisih.
- Tabel batas informasi: apa yang dipakai (label 86 CT, gambar 256 CT) dan yang tidak pernah dipakai di training (mask 256 CT, label test).
- Ancaman validitas yang harus ditulis: 1 fold; epoch dikurangi; tanpa ensemble 5-fold untuk pseudo-label; rasio tanpa-label:berlabel hanya ≈3:1 (FLARE22 ≈40:1).
- Kriteria berhasil **[usulan, perlu disepakati dosen]**: gap closed ≥ 50% pada massa atau tumor, atau Dice tumor S2 ≥ 95% dari S4 dengan galat volume sebanding. Hasil negatif tetap dilaporkan, disertai analisis kualitas pseudo-label.
- Format hasil tiap run: `../results/README.md`; kolom metrik per CT: `PER_CASE_COLUMNS` di `code/common/runlog.py`.

### 3.9 Data primer RSUA (opsional) [Cowork]

- Hanya uji eksternal awal; tidak untuk training atau pemilihan model. Model yang sudah dikunci dijalankan pada CT lokal (`../RSUA/`, 10 CT).
- Bila ada mask radiolog: Dice, NSD, galat volume per kasus. Bila hanya CT: penilaian visual terstruktur (skala 1–4) dan volume prediksi. Laporkan per kasus, tanpa klaim statistik kuat.
- Cek dulu: izin etik, fase kontras, keberadaan tumor/kista, ketebalan irisan. Bukan syarat inti.

### 3.9b Uji eksternal RCC-AID (opsional) [keputusan Cathleen 2026-11-29]

- Peran: hanya evaluasi. Model final tiap skenario (dilatih di KiTS23) dijalankan pada 142 CT RCC-AID. Tidak dipakai untuk training, pseudo-label, pemilihan model, atau tuning.
- Pertanyaan yang dijawab: apakah keuntungan pseudo-label/SSL di KiTS23 tetap ada di data rumah sakit lain (pseudo-label bisa memperkuat bias domain sumber). Inti TA tidak bergantung pada uji ini.
- Ditolak (diskusi 2026-11-29): RCC-AID sebagai data latih tambahan (mengaburkan makna 25%, efek domain bercampur dengan efek metode, kehilangan uji eksternal) dan replikasi pipeline penuh di RCC-AID (test ±22 CT terlalu kecil untuk membedakan skenario, butuh patient_id, ±4–6 run tambahan).
- Kalau dikerjakan: (1) cek protokol anotasi RCC-AID (definisi kista); (2) unduh `metadata.csv` Zenodo untuk patient_id, karena satu pasien bisa punya beberapa CT (fase berbeda), sehingga bootstrap harus per pasien dan jumlah pasien efektif < 142; (3) irisan median 5 mm, laporkan sebagai bagian dari pergeseran domain; (4) tambahkan split `external` di `code/common/infer.py` (belum ada).
- Waktu: hanya inferensi + metrik, tanpa training. Dikerjakan setelah skenario inti selesai (slot minggu 8 bersama RSUA).

### 3.10 Komputasi dan jadwal [belum diukur]

- Runtime nnU-Net Revisited (KiTS fold 0, A100 40 GB, 1000 epoch): nnU-Net 8,88 jam (VRAM 6,9 GB, Dice 86,25); ResEnc M 11,39 jam (8,8 GB, 87,91); ResEnc L 35,28 jam (24,2 GB, 88,60); Auto3DSeg SegResNet 39,72 jam (20,3 GB, 83,73).
- A6000: tidak ada benchmark resmi. Konversi A100 × 1,5–1,9 (benchmark pihak ketiga) → nnU-Net ≈13,5–17 jam (1000 epoch) atau ≈6,8–8,5 jam (500 epoch). Dokumen Cowork memakai asumsi 45–60 detik/epoch → 6–8,5 jam (500 epoch); bila 90 detik/epoch, semua ×1,5–2.
- Ukur sebelum percaya: `nnUNetTrainerBenchmark_5epochs` (dengan data loading) dan `..._noDataLoading` (GPU murni); bila jauh berbeda, CPU yang membatasi (naikkan `nnUNet_n_proc_DA`).
- Prediksi pseudo-label 256 CT tanpa TTA ≈0,5–2 jam; evaluasi 74 CT dengan TTA ≈40 menit–2,5 jam.
- Total training: minimal ≈18–26 jam; disarankan ≈30–43 jam; lengkap ≈39–56 jam + 1–2 minggu implementasi.
- Gerbang minggu 1: bila >90 detik/epoch → rencana hemat komputasi: kurangi run; epoch 250 (LR poly mengikuti total epoch, jadi bukan sama dengan menghentikan run 1000 epoch di epoch 250); percepat inferensi; crop ROI ginjal dengan model siap pakai (laporkan % voxel lesi yang tertangkap); `3d_lowres` terakhir.

Jadwal 10 minggu [Cowork]:

| Minggu | Kegiatan | Gerbang keputusan |
|---|---|---|
| 1 | Siapkan data dan split; benchmark 5 epoch; uji inferensi 5 CT | >90 detik/epoch → hemat komputasi |
| 2 | Pilot S1 500 vs 1000 epoch; latih S4 | pilih 500 atau 1000 epoch |
| 3 | Prediksi pseudo-label; latih S2; periksa skor seleksi di data val | |
| 4 | Latih S2+ | |
| 5–6 | Mean Teacher/CPS (batas akhir minggu 6) atau pengulangan subset | hentikan bila mepet |
| 7 | Evaluasi lengkap di test; analisis kualitas pseudo-label, per ukuran tumor, kista | |
| 8 | (Opsional) uji eksternal RSUA dan/atau RCC-AID, atau kurva fraksi label | hanya bila minggu 1–7 sesuai jadwal |
| 9–10 | Penulisan, ablation, bab keterbatasan | |

### 3.11 Risiko dan mitigasi [Cowork]

- Manfaat semi-supervised kecil pada 25% label → hasil kecil tetap temuan sah; opsional 10% label.
- Selisih antar skenario kecil karena faktor acak → bootstrap per pasien; ulang dengan subset label lain.
- Dice kista tidak stabil (0,17–0,76 antar studi) → kista metrik sekunder; utama = tumor dan massa.
- Mean Teacher/CPS tidak stabil atau lama diimplementasikan → dikerjakan setelah skenario inti, batas minggu 6.
- Izin data primer terlambat → data primer bukan syarat inti.
- Waktu training lebih lama dari estimasi → rencana hemat komputasi (§3.10).

### 3.12 Keputusan terbuka dan ketidaksesuaian antar sumber

1. Persetujuan pembimbing: laporan 21 Nov berstatus "menunggu persetujuan"; sekarang tidak diketahui.
2. Peran Mean Teacher dan CPS: paste memuat keduanya sebagai skenario; dokumen 26 Nov menaruhnya di Plan D (opsional, pilih satu, risiko tinggi).
3. Seleksi pseudo-label: paste menyebut dua opsi ("50% paling yakin" atau "buang yang probabilitasnya kurang dari sekian persen"); dokumen 27 Nov memutuskan per CT 50% dan membuang opsi per voxel/ambang.
4. S2-acak (ada di dokumen dan diagram 26–27 Nov) dikeluarkan oleh Cathleen pada 2026-11-29. Diagram `diagram_pseudolabel_s1_s2_s2plus.png` masih menggambarkannya.
5. Bobot konsistensi Mean Teacher: dokumen 0→0,1; paste tanpa nilai. λ CPS 0→0,5: hanya di paste, belum diverifikasi.
6. CPS: model evaluasi (A/B/gabungan) belum ditetapkan; belum punya kode S.
7. `ringkasan-ta-segmentasi-3d-kits23.md` (21 Nov) usang: memakai MONAI SegResNet, cabang dari checkpoint bersama, dan ambang confidence per voxel.
8. Judul akhir; satu anggaran label (25%) atau dua (10% dan 25%).
9. Penamaan folder (`1a/1b_100persen_*`, `2_25persen`, `3a/3b`, …) dan ID dataset nnU-Net 501–504, 506: **[usulan]**, diubah cukup di `code/common/config.py`.
10. ~~RCC-AID dipakai atau hanya disimpan?~~ **Diputuskan Cathleen 2026-11-29:** RCC-AID tidak ikut training, val, atau split. Eksperimen memakai KiTS23 saja. RCC-AID dicatat sebagai **uji eksternal opsional** (§3.9b).

---

## 4. Angka referensi

Semua [Cowork]; sumber primer belum dibuka ulang.

| Angka | Nilai | Sumber yang dikutip |
|---|---|---|
| nnU-Net default, 5-fold CV, KiTS23 (100% label) | Dice ginjal+massa 0,967; massa 0,837; tumor 0,797 | arXiv 2511.04334 / PMC13396184 |
| nnU-Net Revisited, KiTS fold 0, rata-rata Dice | nnU-Net 86,25; ResEnc M 87,91; ResEnc L 88,60 | arXiv 2404.09556, suppl. |
| Juara KiTS23 (ensemble MONAI Auto3DSeg), test resmi | Dice rata-rata 0,835; NSD 0,723; tumor 0,756 | arXiv 2310.04110 |
| Peringkat 5 KiTS23 (berbasis nnU-Net) | Dice 0,807; NSD 0,691; tumor 0,713 | arXiv 2312.05528 |
| Krenzer dkk. (preprint), KiTS23, 10% label | baseline nnU-Net 0,942 / 0,727 / 0,674; + pretraining RBK 0,950 / 0,753 / 0,705 | Research Square |
| Dice kista (bukan metrik resmi) | 0,17–0,21 (nnU-Net region-based, val); 0,51 (tim lain, val); 0,69 (test, ensemble 2.5D); 0,76 (MTAN, KiTS21) | arXiv 2309.02001; 2311.15586; MTAN |
| MTAN (Mean Teacher + AN-Net), KiTS21 | ginjal 0,977; massa 0,886; tumor 0,861; kista 0,759 | PubMed 37718833 |
| UA-MT, MRI atrium kiri 3D | 16 berlabel 86,03; +64 tanpa label 88,88; 80 berlabel 91,14 (Dice %) | arXiv 1907.07034 |
| FLARE22 | seleksi stabilitas ≈ +0,004 Dice (organ); 3D-CPS +0,017 | makalah FLARE22 |
| LiTS 10% label, tumor | supervised 33,7 → Mean Teacher 35,8, CPS 35,0 | arXiv 2508.04044 |
| Dynamic Resolution Network (KiTS23) | +1,2% ginjal, +3,9% tumor+kista, +4,9% tumor vs nnU-Net | Springer |
| Perkiraan Cowork untuk TA ini (bukan hasil) | S4: ginjal+massa 0,95–0,96; massa 0,78–0,84; tumor 0,73–0,80; S1 beberapa poin di bawahnya | laporan 21 Nov |

Angka absolut TA ini tidak dibandingkan langsung dengan leaderboard karena split dan data test berbeda.

## 5. Sumber

PDF dan peta bacaan (paper untuk bagian apa, mana penelitian sebelumnya): `paper/README.md`. Tidak ada PDF (berbayar atau bukan paper): MTAN (Sun dkk. 2023, https://doi.org/10.3233/XST-230133), Dynamic Resolution Network (Liu & Han, https://link.springer.com/chapter/10.1007/978-3-031-54806-2_3), nnU-Net versi Nature Methods 2021 (versi arXiv ada di `paper/`).

Tautan lain: halaman KiTS23 https://kits-challenge.org/kits23/ · statistik label (sekunder) https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/KiTS23.md · dokumentasi nnU-Net v2 https://github.com/MIC-DKFZ/nnUNet · SSL4MIS (kode, MIT) https://github.com/HiLab-git/SSL4MIS · kode ST++ https://github.com/LiheYoung/ST-PlusPlus · kode UA-MT https://github.com/yulequan/UA-MT · CLAIM 2024 https://pubs.rsna.org/doi/10.1148/ryai.240300.

## 6. Fakta teknis nnU-Net yang dipakai

- 1 epoch nnU-Net = 250 iterasi latih + 50 iterasi validasi (tanpa update). Default 1000 epoch = 250.000 iterasi = 500.000 patch (batch 2). Waktu ∝ jumlah iterasi × biaya per iterasi; tidak bergantung pada jumlah CT. `nnUNetTrainer_500epochs` = ½, `_250epochs` = ¼ waktu (ada di `variants/training_length`, dicek sesi Cowork di nnU-Net 2.8.1).
- Satu angka waktu = satu fold. Rancangan ini memakai satu split tetap, 5 fold tidak wajib.
- nnU-Net tidak deterministik: tulis "pelatihan ulang", bukan "seed". Split harus per pasien.
- Cascade nnU-Net lebih berat, bukan hemat komputasi; tidak dipakai.

## 7. Riwayat rencana dan sesi

| Tanggal | Peristiwa |
|---|---|
| 2026-11-21 | Sesi Cowork (`session_011TnHajTmiDFNjMufSB6z4b`, remote; transkrip tidak bisa dibaca): ringkasan dan laporan perubahan arah ke semi-supervised KiTS23 |
| 2026-11-22 | Cowork: diagram alur FLARE22 dan rancangan S1/S2/S4 |
| 2026-11-26 | Cowork: rencana Plan A–F, detail Mean Teacher dan pseudo-label, presentasi |
| 2026-11-27 | Cowork: seleksi pseudo-label per CT (S2+, S2-acak); diagram Mean Teacher, CPS, pseudo-label |
| 2026-11-28 | Cathleen menempel skenario baru (Baseline, Pseudolabel, Mean Teacher, CPS). Sesi Claude Code `98915d03`: baca dokumen Cowork, cek data KiTS23, buat `1NEW` |
| 2026-11-29 | Fokus `1NEW` dipersempit ke rencana baru; dibuat `paper/`, `code/`, `results/`. Cathleen: hanya S2 dan S2+ (tanpa S2-acak); minta kode latih 100% (1000 dan 500 epoch) dan 25% (500 epoch) dengan nnU-Net terbaru, kode inferensi semua data, dan folder `dataset/` (KiTS23 + RCC-AID). Folder lama dipindah ke `archived/`. Trainer Mean Teacher dan CPS, smoke test lulus. Diskusi RCC-AID → diputuskan: eksperimen KiTS23 saja, RCC-AID uji eksternal opsional; RSUA (anotasi sedikit) tetap uji eksternal klinis opsional |

## 8. Naskah TA (.docx): ditunda

- Belum dibuat. Rencana: skill `claude-scientific-writer:docx`, ikuti format dokumen lama `../2410/Cathleen_Gracia_Proposal.docx` (template EF234702; gaya "Isi Proposal", "Isi Daftar", "Pustaka", "Keterangan"; rujukan numerik [n] urut kemunculan; tiap referensi punya komentar Word berisi tautan dan apa yang dicek).
- Cathleen mengedit docx sendiri di Word: bangun dari file hidup, jangan dari salinan lama.
- Tulis klaim efek yang belum terbukti sebagai hipotesis (aturan §0).
