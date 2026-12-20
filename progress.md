# progress.md — kemajuan TA

Terakhir diperbarui: 2026-12-20.
Legenda: `[x]` selesai dan ada buktinya · `[ ]` belum · `[?]` belum diketahui, perlu konfirmasi Cathleen.
Rencana dan sumber: `knowledge.md`. Versi sederhana: `summary.md`.

## Posisi sekarang (per 2026-12-20)

- **Metodologi final terkunci** (`../rancangan_skenario_baru.md`, 2026-12-19): lengan 10% label (34 CT berlabel + 308 tanpa label, 3 subset beririsan *seed* `42`, `8760`, `432`), **8 skenario inti** (500 epoch: `S-100`, `S-10`, `S-PL`, `S-PLstab`, `S-PLrand`, `S-BCP`, `S-AD-MT`, `S-CPS`) + referensi sensitivitas `S-100 (1000ep)`.
- **Kode branch `new` (commit `27fd94b`)** lulus **100% uji modul + `smoke_test.py` CPU** (2026-12-20).
- **Audit normalisasi HU nyata (`audit_norm_stats.json`)** selesai di Colab L4 (`Dataset502`: mean 104,71, std 75,45, p0,5 −58,00, p99,5 316,00 HU; `|Δmean| ≤ 3,62 HU` pada 3 *seed*).
- **Training `2_10persen`** (*teacher* `S-10` baru dengan 3 *checkpoint* `167`/`333`/`500`) **sedang berjalan di Colab Pro L4** dengan W&B `jeremymattathiasmboe-ai-research/kits23-new`.
- **Proposal v3** (`../proposal_v3_20261219/Proposal_TA_Cathleen_Gracia_v3_20261219.docx`, 40 hlm.) dan **daftar perbaikan v4** (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`, 15 temuan) telah dibuat.
- **Arsip `paper/`** lengkap termasuk `4_meanteacher_cps/Zhao2024_AD-MT.pdf` (`arXiv:2311.17325v2`, ECCV 2024). **74 CT uji internal tetap dikunci.**

## Checklist

### A. Keputusan dan persetujuan

- [x] Rancangan metodologi final terkunci setelah 2 putaran review Claude Opus 5.5 & Codex Astra 6.3 (`../rancangan_skenario_baru.md`, 2026-12-19)
- [x] 8 skenario inti + `S-100 (1000ep)` referensi sensitivitas ditetapkan (`S-PLu` diganti `S-PLstab` adaptasi ST++ Tahap 1; `S-PLrand` wajib 3 *seed*; `PLBalanced` 1:1; metode *online* = `S-BCP`, `S-AD-MT`, `S-CPS`)
- [x] RCC-AID dikeluarkan dari proposal (sejak v2, 2026-12-15); eksperimen inti KiTS23 saja
- [x] Hierarki *endpoint* evaluasi dikunci sebelum membuka 74 CT uji (1 primer `S-PLstab − S-PLrand` + 5 sekunder utama Holm $\alpha=0{,}05$ vs `S-10`)
- [?] Persetujuan final pembimbing atas Proposal v3/v4, judul akhir, & daftar kopembimbing/penguji
- [?] Status data RSUA (opsional non-inti; izin etik)
- [?] Tenggat TA

### B. Kerangka proyek & kode (branch `new`)

- [x] `paper/`: 34 file PDF (33 judul unik, termasuk `4_meanteacher_cps/Zhao2024_AD-MT.pdf` disalin & diverifikasi 2026-12-20) + `README.md` peta bacaan
- [x] `code/` branch `new` commit `27fd94b`: implementasi penuh `PLstab`, `PLBalanced`, `S-BCP`, `S-AD-MT`, `S-CPS`, proyeksi hierarki *bottom-up*, `audit_norm_stats.py`, dan proteksi `_PairedLoader` + anti-cache basi; **lulus 100% uji modul + `smoke_test.py` CPU (2026-12-20)**
- [x] `results/`: format run seragam (`results/README.md`)
- [x] `dataset/`: KiTS23 + RCC-AID (`case_stats.csv` terverifikasi 2026-11-29)
- [x] Lingkungan training siap: PC RTX 5090 (venv `~/venvs/kits`, torch `2.11.0+cu128`, `nnunetv2 2.8.1`, smoke test GPU lulus 2026-12-10) + Colab Pro L4 (W&B `jeremymattathiasmboe-ai-research/kits23-new`)
- [ ] Smoke test GPU 1× + benchmark 5–10 epoch pada $128^3$ untuk `S-BCP`, `S-AD-MT`, `S-CPS`

### C. Data, split, & audit normalisasi

- [x] KiTS23 lengkap di PC: 489 CT (39,2 GB) dan 489 file label; semua bertumor, 248 berkista (189 dengan ≥1 mL)
- [x] `splits/split.json` (342/73/74, tanpa tumpang tindih), `splits/labeled_25.json` (86/256), serta 3 subset lengan 10%: `labeled_10.json` (seed 42), `labeled_10_s8760.json`, `labeled_10_s432.json`
- [x] Dataset nnU-Net 502 dan 501 + plan/preprocess + `splits_final.json` (plans sama: patch 128³, batch 2)
- [x] Benchmark RTX 5090 (`nnUNetTrainerBenchmark_5epochs`, 502): median 19,1 detik/epoch (2026-12-10)
- [x] **Audit normalisasi HU nyata (`audit_norm_stats.json`)** selesai di Colab L4 (2026-12-20): `Dataset502` mean 104,71 / std 75,45 / p0,5 −58,00 / p99,5 316,00 HU; seed 42 `Δmean −0,02 / Δstd +5,22`; seed 8760 `Δmean +3,62 / Δstd +3,00`; seed 432 `Δmean −2,21 / Δstd +8,09` HU

### D. Eksperimen inti (rancangan final 8 skenario + `S-100 1000ep`)

- [x] Studi awal (baseline arsip): `1b_100persen_500ep` (3,79 jam, val Dice 0,9606 / 0,8137 / 0,7675), `2_25persen`, serta uji awal 10% lama (`results/README.md`)
- [ ] **`S-10` baru** (`2_10persen`, 3 *checkpoint* `167`/`333`/`500`) di 3 *seed* (`42`, `8760`, `432`) — **`2_10persen` sedang berjalan di Colab Pro L4 (W&B `jeremymattathiasmboe-ai-research/kits23-new`)**
- [ ] **`S-100 (1000ep)`** (referensi sensitivitas default nnU-Net)
- [ ] Inferensi 3 *checkpoint* pada 308 CT tanpa label (`--disable_tta`, tanpa `.npz`) + hitung skor stabilitas `s_i` (`S-PLstab`) + verifikasi korelasi pada 73 CT val
- [ ] *Offline* (`PLBalanced` 1:1, 3 *seed*): `S-PL`, `S-PLstab`, `S-PLrand`
- [ ] *Online* (3 *seed*, setelah benchmark GPU 5–10 ep): `S-BCP`, `S-AD-MT`, `S-CPS`

### E. Evaluasi akhir & naskah proposal/TA

- [ ] Evaluasi seluruh model final di **74 CT uji internal** (sekali, setelah seluruh skenario inti terkunci), bootstrap 10.000× primer, uji permutasi Holm sekunder, NSD presisi resmi KiTS23, galat volume, & analisis eksploratif (kista, stratifikasi diameter tumor, bias ukuran)
- [x] Draf Proposal v3 (`../proposal_v3_20261219/Proposal_TA_Cathleen_Gracia_v3_20261219.docx`, 40 hlm.) & daftar perbaikan v4 (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`, 15 temuan)
- [ ] Terapkan 15 temuan perbaikan menuju Proposal v4 (termasuk audit HU nyata & 5 diagram) + isi placeholder kopembimbing/penguji
- [ ] (Opsional) uji eksternal RSUA (bila izin etik tersedia) & skenario cadangan (`S-PLstab` 2-Tahap / `S-DyCON` / ablasi `fg=0.0` / `ResEnc M`)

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

- **2026-12-20 (sinkronisasi kode branch `new`, audit HU, Colab Pro L4, & daftar perbaikan v4)**
  - Branch `new` commit `27fd94b` (`feat(code): implementasi metodologi SSL baru (PLstab, PLBalanced, BCP, AD-MT, CPS)`) lulus **100% uji modul + `smoke_test.py` CPU**.
  - **Audit normalisasi HU nyata (`audit_norm_stats.json`)** selesai dijalankan di Colab L4: `Dataset502 plans` mean `104,71`, std `75,45`, p0,5 `−58,00`, p99,5 `316,00` HU; selisih 34 CT berlabel per *seed*: seed `42` (`Δmean −0,02`, `Δstd +5,22`, `Δp0,5 −13,00`, `Δp99,5 +10,00`), seed `8760` (`Δmean +3,62`, `Δstd +3,00`, `Δp0,5 −4,00`, `Δp99,5 −14,00`), seed `432` (`Δmean −2,21`, `Δstd +8,09`, `Δp0,5 −11,00`, `Δp99,5 +8,00` HU).
  - **Training `2_10persen`** (*teacher* `S-10` baru) **sedang berjalan di Colab Pro L4** dengan W&B `jeremymattathiasmboe-ai-research/kits23-new`.
  - **Daftar perbaikan Proposal v4** (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`) selesai disusun berdasarkan audit `.docx` v3 vs `rancangan_skenario_baru.md` vs kode `27fd94b` vs 5 diagram PNG: **15 temuan** (5 kritis/teknis: urutan Kode Semu `S-AD-MT`, istilah kotak acak `S-BCP`, ambang `>= 0,75`, penjelasan konvensi *loss* negatif nnU-Net Opsi A, hapus klaim lama `3,8 jam`; 5 penting termasuk memasukkan hasil audit HU nyata; 5 visual/diagram).
  - PDF `Zhao2024_AD-MT.pdf` (`arXiv:2311.17325v2`, ECCV 2024; `2.213.825` byte) disalin & diverifikasi ke `paper/4_meanteacher_cps/`, serta 4 file dokumentasi (`paper/README.md`, `knowledge.md`, `progress.md`, `summary.md`) disinkronkan 100% dengan metodologi final.
- **2026-12-20 (draf proposal v3)** `../proposal_v3_20261219/Proposal_TA_Cathleen_Gracia_v3_20261219.docx` (40 halaman, PDF `_review/v3_draft.pdf`) dibangun dari `daftar_perbaikan_proposal_v3.md` + `../rancangan_skenario_baru.md`. Skenario: S-100 (500 ep + referensi 1000 ep), S-10, S-PL, S-PLstab (skor kestabilan ST++, K=3 checkpoint, top 50%), S-PLrand, S-BCP, S-AD-MT, S-CPS; 3 subset (42/8760/432). S-PLu dihapus (rumus u buatan sendiri). Penulisan direview Codex `gpt-6.3-astra` (`_review/codex_r1.md`, ronde 2 `codex_r2.md`); temuan A1–A25/B1–B8 diterapkan, kecuali konversi istilah menyeluruh (voxel→voksel, loss→fungsi kerugian) tidak dilakukan. Diagram disederhanakan (`gambar/diagrams.py`). **Galat di daftar**: AD-MT Pancreas 20% tertulis 83,12 (Tabel 4 hlm.12); yang benar 82,61 vs BCP 82,91 (Tabel 3 hlm.10, Pancreas-NIH, V-Net); proposal memakai 82,61. Referensi baru: Zhao 2024 AD-MT (PDF di `paper/4_meanteacher_cps/`), Sun 2023 MTAN, Li & Qin 2026, Rahman 2026 ExiST, Holm 1979, Amin dkk. 2017 (AJCC; daftar editor ditulis dari ingatan, Crossref tanpa editor, perlu dicek). Placeholder tersisa: kopembimbing dan penguji.
- **2026-12-19 (cek metode SSL 2024–2026)** 7 PDF arXiv dicek (ABD, AllSpark, UniMatch V2, SemiSAM+, DINO-Mix, Li & Qin ICML 2026, ExiST) + abstrak MTAN (PubMed 37718833); tabel di `knowledge.md` §4.1. Temuan: (1) metode TA bukan SOTA; metode baru kebanyakan 2D/MRI/citra alami/organ CT dan memakai foundation model. (2) MTAN (2023) sudah memakai Mean Teacher untuk ginjal, tumor, dan kista di KiTS19/KiTS21, sehingga klaim v2 "SSL di KiTS19 hanya menilai ginjal" (`content_bab2.py:49-53, 143`) perlu dikoreksi; proposal belum diubah. (3) Li & Qin 2026 mendukung 3 seed + checkpoint akhir. (4) ExiST relevan untuk analisis bias ukuran. Saran (belum diputuskan): tetap nnU-Net saja; jangan klaim SOTA. Atas permintaan Cathleen, 6 kandidat celah dicatat di `knowledge.md` §4.1 tanpa mengubah proposal. Usulan perbaikan metodologi [usulan, belum diputuskan]: (a) S-PLrand di 3 subset (+2 run); (b) tetapkan endpoint utama = Dice tumor S-PLu − S-10, perbandingan lain sekunder; (c) bootstrap gabungan 3 subset per CT; (d) analisis tanpa training: kurva retensi 25/50/75%, korelasi parsial u–Dice dengan volume dikendalikan, Dice kista pseudo-label terpilih; (e) opsional S-PLoracle seed 42. Jumlah CT per kelompok ukuran (d ≤4 / 4–7 / >7 cm): latih 177/103/62, validasi 34/23/16 (dihitung dari `case_stats.csv`; data uji tidak disentuh), sehingga IK per kelompok di data uji akan lebar.

- **2026-12-15 (draf proposal v2)** `../proposal_v2_20261215/` (docx 32 halaman) dari review `../proposal_v1_20261213/review_dan_pengembangan_proposal.md`. Keputusan Cathleen: RCC-AID dihapus; MT/CPS diperbaiki sesuai review. Default (tidak dijawab): tambah S-PLrand (154 acak, seed 42), S-PL di 3 seed, analisis bias ukuran tumor (u vs volume, strata d ≤4/4–7/>7 cm) dan metrik kista; S-PLu++ tidak dimasukkan; nama penguji tetap placeholder. Rancangan v2 MT: derau independen di student dan teacher (Tarvainen 2017 hlm. 3), EMA α_t = min(1−1/(t+1), 0,99), 1/3 patch tanpa label di sekitar prediksi S-10. CPS: L_cps = Dice+BCE pada patch berlabel dan tanpa label (3D-CPS hlm. 5), derau independen A/B. **Kode belum diubah**: `config.SSL_LABELED_JSON` masih `labeled_25.json` dan dataset 506 masih 86+256 (bug, wajib diperbaiki sebelum S-MT/S-CPS); trainer MT/CPS belum sesuai rancangan v2. Referensi diverifikasi (12 ke versi terbit; Myronenko/Uhm/Stoica jadi 2024, Alonso-Monsalve jadi 2026 Scientific Reports; baru: Bai 2023, Yang 2023 UniMatch, Yang 2025 nnFilterMatch, Zhuang 2023, Jiang 2026). Angka S-PLu seed 432 (0,941/0,732/0,708) dari ringkasan GPU, belum ada di branch results.
- **2026-12-13 (draf proposal v1)** Draf proposal ditulis di `../proposal_v1_20261213/` (docx 30 halaman, templat 2410, struktur Bab III mengikuti proposal Ryan, sitasi APA). Isi: skenario S-100, S-10, S-PL (seed 42), S-PLu, S-MT, S-CPS; lengan 25% tidak dimasukkan; tanpa kontrol acak (ditulis sebagai keterbatasan); RCC-AID ditandai kuning + komentar Word karena belum pasti. Subbab 3.4 Hasil Uji Awal memakai angka seed 42 (results/README) dan seed 8760/432 dari laporan GPU (belum dicek lokal; S-PLu seed 432 tertulis "berjalan"). Pembangun: `build/build.py` lalu `build/word_update.ps1`.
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

## Langkah berikutnya

1. Selesaikan training `2_10persen` (*teacher* `S-10` baru dengan 3 *checkpoint* `167`/`333`/`500`) di ketiga *seed* (`42`, `8760`, `432`) serta inferensi 3 *checkpoint* untuk skor stabilitas `S-PLstab`.
2. Jalankan benchmark GPU 5–10 epoch pada $128^3$ untuk `S-BCP`, `S-AD-MT`, dan `S-CPS` guna memverifikasi durasi (< 140 detik/epoch) & *peak VRAM* sebelum membuka antrian penuh.
3. Jalankan seluruh skenario inti *offline* (`S-PL`, `S-PLstab`, `S-PLrand` dengan `PLBalanced` 1:1) & *online* (`S-BCP`, `S-AD-MT`, `S-CPS`) + `S-100 (1000ep)`.
4. Terapkan 15 temuan pada `../proposal_v4_review/daftar_perbaikan_proposal_v4.md` untuk membangun Proposal v4 dan lengkapi placeholder kopembimbing/penguji.
5. Buka dan evaluasi **74 CT uji internal** hanya satu kali setelah seluruh model final selesai dan terkunci.
