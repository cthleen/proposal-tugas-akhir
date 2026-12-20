# knowledge.md — memori kerja Claude untuk TA Cathleen (rencana baru)

Fungsi: pusat pengetahuan proyek untuk Claude: rencana, angka, sumber paper, struktur folder. Baca file ini lebih dulu di setiap sesi baru, lalu `progress.md`.
Versi sederhana untuk manusia: `summary.md`. Folder `proposal-tugas-akhir` (dulu `1NEW`) hanya memuat rencana baru (semi-supervised pada KiTS23).
Terakhir diperbarui: 2026-12-20.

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
- Lingkungan training aktual: PC training 1× NVIDIA RTX 5090 (32 GB, venv `~/venvs/kits`, Python 3.12, PyTorch `2.11.0+cu128`, `nnunetv2 2.8.1`) dan Google Colab Pro (NVIDIA L4 24 GB). Pelacakan W&B: studi awal `jeremymattathiasmboe-ai-research/kits23-ssl`; eksperimen metodologi final (branch `new`) `jeremymattathiasmboe-ai-research/kits23-new`.
- Belum diketahui/belum final: nama kopembimbing (bila ada) & penguji pada lembar pengesahan, tenggat TA, status izin etik data RSUA.

## 2. Struktur folder `proposal-tugas-akhir`

| Path | Isi | Status |
|---|---|---|
| `knowledge.md`, `progress.md`, `summary.md` | memori kerja, kemajuan harian, ringkasan untuk manusia | sinkron 2026-12-20 |
| `paper/` | 34 file PDF (33 judul unik, termasuk `4_meanteacher_cps/Zhao2024_AD-MT.pdf`) + `README.md` | aktif |
| `code/` | branch `new` (commit `27fd94b`): implementasi metodologi final (`PLstab`, `PLBalanced`, `S-BCP`, `S-AD-MT`, `S-CPS`, `audit_norm_stats.py`, `common/`); lulus 100% uji modul + `smoke_test.py` CPU (2026-12-20) | siap & teruji CPU |
| `results/` | `results/<skenario>/<YYYYMMDD-HHMMSS>/`; hasil studi awal 25% & 100% 500 ep tercatat di `results/README.md` | aktif |
| `dataset/` | KiTS23 + RCC-AID (`image/`, `segmentation/`, `manifest.csv`, `case_stats.csv`); eksperimen inti memakai KiTS23 saja | dibuat 2026-11-29 |
| `splits/` | `split.json` (342/73/74), `labeled_25.json` (86/256), `labeled_10.json` (seed 42), `labeled_10_s8760.json`, `labeled_10_s432.json` | terkunci |
| naskah `.docx` | Draf Proposal v3 (`../proposal_v3_20261219/`, 40 hlm.) & daftar perbaikan v4 (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`, 15 temuan) | aktif (v3 → v4) |

Sumber rancangan final: `../rancangan_skenario_baru.md` (FINAL 2026-12-19 setelah 2 putaran review Claude Opus 5.5 & Codex Astra 6.3). Arsip sesi lama: `../2410/new/` dan data mentah asli: `../archived/KiTS23`, `../archived/RCC-AID`.

## 3. Rencana saat ini (FINAL per 2026-12-20)

Acuan tunggal: `../rancangan_skenario_baru.md` (FINAL setelah 2 putaran review Claude Opus 5.5 & Codex Astra 6.3) dan kode branch `new` commit `27fd94b`. Rancangan lama lengan 25% / skor `u` buatan sendiri (`S-PLu`) / Mean Teacher MSE telah digantikan sepenuhnya oleh rancangan final di bawah ini.

### 3.1 Lingkup tetap dan hipotesis penelitian

- **Fokus:** Perbandingan metode pembelajaran semi-supervised *offline* (`S-PL`, `S-PLstab`, `S-PLrand`) dan *online* (`S-BCP`, `S-AD-MT`, `S-CPS`) pada kerangka tulang punggung tunggal `nnU-Net v2.8.1` (`3d_fullres`, *region-based*) untuk segmentasi 3D ginjal, massa, tumor, dan analisis eksploratif kista pada CT KiTS23 dengan **10% data berlabel** (34 CT berlabel + 308 CT tanpa label) diulang pada **3 subset beririsan** (*seed* `42`, `8760`, `432`).
- **Hipotesis yang akan diuji (belum dibuktikan hingga 74 CT uji dievaluasi):**
  1. Seleksi pseudo-label berbasis stabilitas 3 *checkpoint* (`S-PLstab`, adaptasi Tahap 1 ST++) diduga menghasilkan Dice tumor lebih tinggi daripada seleksi acak berjumlah sama (`S-PLrand`) pada 10% label (*endpoint* primer).
  2. Metode SSL *offline* dan *online* (`S-PL`, `S-PLstab`, `S-BCP`, `S-AD-MT`, `S-CPS`) akan diuji apakah masing-masing meningkatkan Dice tumor dibanding baseline *supervised* 10% (`S-10`) dan seberapa besar celah menuju `S-100` yang dapat ditutup (*endpoint* sekunder utama).
  3. Pengaruh ukuran tumor dan keberadaan kista terhadap kualitas pseudo-label serta performa antar-metode akan diuji secara eksploratif.

### 3.2 Data, split, dan audit normalisasi HU nyata

- **[lokal, 2026-11-29]** `dataset/case_stats.csv`: KiTS23 publik 489 CT (semuanya bertumor; 248 berkista; volume tumor median 32,3 mL, min 0,2, maks 2.590,8 mL). Orientasi seragam IPL, label 0–3. Eksperimen inti **hanya memakai KiTS23** (RCC-AID dikeluarkan dari proposal v2/v3).
- **[lokal, 2026-11-29]** Pembagian utama per pasien (`splits/split.json`, seed 42, 70/15/15): **342 latih / 73 validasi / 74 holdout uji internal** (berkista: latih 52,9%, val 41,1%, uji 50,0%). **74 CT uji dikunci** hingga seluruh model final selesai dilatih dan dipisahkan dari alur setup rutin.
- **[lokal, 2026-12-12]** Lengan utama **10% label**: **34 CT berlabel + 308 CT tanpa label**, diulang pada **3 subset beririsan** (*seed* `42`, `8760`, `432`), diambil terstratifikasi (kista × tercile volume tumor) dari 86 CT studi pendahuluan 25% (`splits/labeled_10.json`, `labeled_10_s8760.json`, `labeled_10_s432.json`; irisan antar-subset 32,35%–41,18%, 70 CT unik, 4 CT muncul di ketiga subset). Keterbatasan: ketiganya berasal dari himpunan 86 CT yang sama sehingga tidak saling bebas penuh.
- **[lokal, 2026-12-19]** Sebaran ukuran tumor (diameter bola ekuivalen `≤4 / 4–7 / >7 cm` dari `case_stats.csv`): latih 177/103/62, validasi 34/23/16 (data uji tidak disentuh).
- **[lokal, 2026-12-20, Colab L4 — `audit_norm_stats.json`]** Audit kuantitatif normalisasi CT terhadap *plans* bersama `Dataset502` (Debat 2 terkunci: mempertahankan *plans* `Dataset502` demi kompatibilitas lintas skenario dan melaporkan selisih HU di Bab Keterbatasan):
  - **`Dataset502 plans`:** `mean = 104,71 HU`, `std = 75,45 HU`, `p0,5 = −58,00 HU`, `p99,5 = 316,00 HU` (rentang ~374 HU).
  - **Selisih 34 CT berlabel per *seed* terhadap `Dataset502 plans`:**
    - *Seed* `42`: `Δmean = −0,02 HU`, `Δstd = +5,22 HU`, `Δp0,5 = −13,00 HU`, `Δp99,5 = +10,00 HU`
    - *Seed* `8760`: `Δmean = +3,62 HU`, `Δstd = +3,00 HU`, `Δp0,5 = −4,00 HU`, `Δp99,5 = −14,00 HU`
    - *Seed* `432`: `Δmean = −2,21 HU`, `Δstd = +8,09 HU`, `Δp0,5 = −11,00 HU`, `Δp99,5 = +8,00 HU`
  - **Catatan:** Selisih rata-rata intensitas sangat kecil (`|Δmean| ≤ 3,62 HU` dari rentang ~374 HU); tetap dicatat secara transparan sebagai keterbatasan penggunaan *plans* bersama.

### 3.3 Tulang punggung, *oversampling* seragam, dan aturan integritas

- **Tulang punggung tunggal:** `nnU-Net v2.8.1`, `3d_fullres`, *region-based training* 3 kanal sigmoid hierarkis ($T \subseteq M \subseteq KM$: ginjal+massa `{1,2,3}`, massa `{2,3}`, tumor `{2}`), *plans* identik (`Dataset502`), *patch* $128^3$, evaluasi akhir `checkpoint_final` + TTA (`--disable_tta` saat inferensi pseudo-label, hanya simpan mask diskrit `.nii.gz` tanpa `.npz`).
- **Anggaran pelatihan:** **500 epoch** (125.000 iterasi) per *run* untuk seluruh 8 skenario inti. *Offline*: *batch* 2 *patch* total; *online*: *batch* **2 *patch* berlabel + 2 *patch* tanpa label** (4 *patch* total/iterasi). **`S-100 (1000ep)`** berfungsi sebagai **referensi sensitivitas** default nnU-Net (bukan gerbang keputusan 500 epoch).
- **Satu *teacher* `S-10` baru per *seed* & anti-cache basi:** `S-10` dilatih ulang pada ketiga *seed* untuk menyimpan 3 *checkpoint* (`167`, `333`, `500`). **`S-PL` *seed* 42 wajib diulang dari `S-10` baru** agar seluruh turunan (`S-PL`, `S-PLstab`, `S-PLrand`, `S-BCP`, serta panduan lokasi `S-AD-MT`/`S-CPS`) bersumber dari *teacher* yang persis sama. `prep_reuse.py` memeriksa checksum/sumber pseudo-label agar cache lama tidak pernah terpakai diam-diam. Selisih `S-10` lama vs baru (*seed* 42) dilaporkan sebagai observasi variabilitas *run-to-run*.
- ***Oversampling* foreground seragam (50% = 1 dari 2 *patch* bawaan nnU-Net):** Seluruh skenario (`S-100`, `S-10`, *offline*, serta `dl_lab` dan `dl_unl` pada *online*) memakai aturan bawaan nnU-Net identik (`oversample_foreground_percent = 0,33`, `probabilistic_oversampling = False` → pada *batch* 2 memaksa 1 dari 2 *patch* = 50% memuat *foreground*). Pada trainer *online*, dataset menunjuk ke `pl_semua_10[_s]` agar `class_locations` dari $M_{i3}$ memandu lokasi *crop* 1 dari 2 *patch* tanpa label, sementara **`_PairedLoader` membuang total `target` unlabeled sebelum sampai ke trainer** (dilindungi runtime check `if target[0].shape[0] != nl: raise RuntimeError(...)`).

### 3.4 Daftar skenario inti (8 skenario — 500 epoch) + 1 referensi sensitivitas (1000 epoch)

| No | Kode | Keluarga | Sumber & Adaptasi Utama | Data Latih & Mekanisme | Subset | Epoch Optimasi |
|---|---|---|---|---|---|---|
| 0 | **`S-100 (1000ep)`** | Referensi sensitivitas | Isensee dkk. (2021) | 342 CT berlabel, 1000 epoch (default nnU-Net) | Semua (1×) | 1000 |
| 1 | **`S-100`** | Referensi *supervised* 100% | Isensee dkk. (2021) | 342 CT berlabel, 500 epoch *(run selesai di studi awal)* | Semua (1×) | 500 |
| 2 | **`S-10`** | Baseline 10% & *teacher* | Isensee dkk. (2021) | 34 CT berlabel; simpan 3 *checkpoint* (`167`, `333`, `500`) | `42`, `8760`, `432` | 500 |
| 3 | **`S-PL`** | *Offline Self-Training* | Lee (2013) | 34 GT + **308 pseudo-label** ($M_{i3}$ dari `S-10` baru), `PLBalanced` 1:1 | `42`, `8760`, `432` | 500 |
| 4 | **`S-PLstab`** *(adaptasi ST++)* | *Offline Selective Self-Training* | Yang dkk. (CVPR 2022, Pers. 4 hlm. 5–6) | Skor stabilitas 3 region $s_i = \text{meanIoU}(M_1, M_3) + \text{meanIoU}(M_2, M_3)$ (`IoU=0` bila kedua mask kosong); pilih **top 50% (154 CT)**; Tahap 1 saja, tanpa Cutout SDA; `PLBalanced` 1:1 | `42`, `8760`, `432` | 500 |
| 5 | **`S-PLrand`** | Kontrol acak 50% | Kontrol metodologis | 34 GT + **154 pseudo-label acak** ($M_{i3}$ dari `S-10` baru), `PLBalanced` 1:1 | **`42`, `8760`, `432`** | 500 |
| 6 | **`S-BCP`** | *Online Teacher–Student* (*Copy-Paste*) | Bai dkk. (CVPR 2023, Pers. 1–10) | Pretrain **wajib** `S-10` *seed* sama; 1 *student* + 1 *EMA teacher* ($\alpha=0{,}99$); 3D *copy-paste* dua arah kotak acak ($\beta=2/3 \Rightarrow 85^3 = 29{,}28\%$ vol, 0 di dalam / 1 di luar, tanpa LCC); `tr_tf` identik di kedua cabang; `Dice + BCE` + DS ($\alpha_{\text{BCP}}=0{,}5$); proyeksi *bottom-up*; evaluasi *student* | `42`, `8760`, `432` | **1000 efektif** *(500 S-10 + 500 BCP)* |
| 7 | **`S-AD-MT`** | *Online Multi-Teacher* | Zhao dkk. (ECCV 2024, Pers. 1–9) | Bobot acak; 1 *student* + 2 *EMA teacher* ($\alpha=0{,}99$); `dl_unl` memakai `weak_tf`; **RPA** ($T_{\max}=125$ iter: $A_1$ intensitas CT grayscale / $A_2$ 3D CutMix); **CCM** (entropi biner Shannon per kanal sigmoid, proyeksi *bottom-up*, `conf_mask = (max(q, 1-q) >= 0,75) & ~changed`, $\tau_c=0{,}75$, $\lambda_u=2{,}0$); evaluasi *student* | `42`, `8760`, `432` | 500 *(+ lokasi $M_{i3}$)* |
| 8 | **`S-CPS`** | *Online Cross-Supervision* | Chen dkk. (CVPR 2021); Huang Y. dkk. (2022, Pers. 1–3) | Bobot acak; 2 jaringan A & B (inisialisasi berbeda), input `tr_tf` **identik tanpa derau tambahan**; $L_{\text{cps}} = L_{\text{cps}}^l + L_{\text{cps}}^u$ (`Dice + BCE`, tanpa faktor `0,5`); proyeksi *bottom-up*; **ramp linear** $\lambda: 0 \to 0{,}5$ (epoch 0–200 lalu konstan); evaluasi jaringan A | `42`, `8760`, `432` | 500 *(+ lokasi $M_{i3}$)* |

### 3.5 Metode *offline* (`S-PL`, `S-PLstab`, `S-PLrand`) dan `PLBalanced` 1:1

- **`nnUNetTrainer_500epochs_PLBalanced` (Debat 1 terkunci):** Menyetarakan eksposur GT untuk `S-PL`, `S-PLstab`, dan `S-PLrand` memakai `sampling_probabilities` (`0,5/34` per CT GT dan `0,5/|U_sel|` per CT pseudo-label sesuai urutan `dataset_tr.identifiers`, tanpa duplikasi file & nol biaya GPU tambahan) → **1,00 *patch* GT/iterasi (125.000 *patch* GT/run)**, sejalan dengan *oversampling* data berlabel ST++ (§3.3 hlm. 4).
- **Seleksi `S-PLstab` (adaptasi ST++ Tahap 1):** Menggantikan skor `u` buatan sendiri (`S-PLu`). Menggunakan 3 *checkpoint* `S-10` (`167`, `333`, `500`) → mask $M_{i1}, M_{i2}, M_{i3}$ pada 308 CT tanpa label (`--disable_tta`). Skor utama adalah **`s` (3 region)**; `s_MT` (massa & tumor) dicatat sebagai analisis sensitivitas. Konvensi penalti: `IoU = 0` bila kedua mask kosong. Dipilih **top 50% (154 CT)** dengan skor stabilitas tertinggi. Tanpa Tahap 2 *relabeling* dan tanpa Cutout SDA (memakai `tr_tf` nnU-Net).
- **Kontrol `S-PLrand` wajib 3 *seed*:** Merevisi keputusan lama 2026-11-29 (yang dulu sempat mengeluarkan kontrol acak). `S-PLrand` dijalankan penuh di *seed* `42`, `8760`, `432` (34 GT + 154 pseudo-label acak) agar efek seleksi stabilitas terpisah bersih dari efek pengurangan jumlah CT pseudo-label.
- **Catatan sejarah FLARE22 (terverifikasi PDF 2026-12-19):** `paper/3_pseudolabel/HuangZ2022_FLARE22-iterative-PL.pdf` Pers. (1) hlm. 5 memakai ketidakstabilan antar-iterasi ($K=3$, ambang $u > 0{,}1$ dibuang, +0,004 mean DSC validasi di Gbr. 3 hlm. 9); menjadi pembanding literatur di Bab II/III.

### 3.6 Metode *online* (`S-BCP`, `S-AD-MT`, `S-CPS`) dan proyeksi hierarki *bottom-up*

- **Proyeksi hierarki *bottom-up* ($T \subseteq M \subseteq KM$):** Pada ketiga trainer *online*, ambang keras memakai **`> 0,5`** (persis decoder nnU-Net `label_handling.py:155-157`), lalu diproyeksikan *bottom-up*: $\hat{M} \leftarrow \hat{M} \lor \hat{T}$, $\widehat{KM} \leftarrow \widehat{KM} \lor \hat{M}$ (terverifikasi identik di seluruh 8 kombinasi biner region).
- **`S-BCP` (Debat 3 terkunci):** `dl_lab` dan `dl_unl` keduanya memakai **`tr_tf` identik** (mencegah *intensity seam shortcut* dari pencampuran `tr_tf` vs `weak_tf`). Pretraining dari `S-10` *seed* yang sama **wajib** (*fail-fast* bila tidak ada/tidak cocok). Masker 3D *zero-centered* berarti **kotak 3D berposisi acak** ($\beta = 2/3 \Rightarrow 85^3$) bernilai `0` di dalam kotak dan `1` di luar kotak. Tanpa *Largest Connected Component* (LCC) agar 2 ginjal & lesi multipel KiTS23 tidak hilang. *Loss* dirata-ratakan antararah `0,5 * (L_in + L_out)` dengan bobot `1` (berlabel) dan $\alpha_{\text{BCP}} = 0{,}5$ (tanpa label) pada seluruh skala *deep supervision*.
- **`S-AD-MT` (Debat 3 terkunci):** `dl_unl` memakai **`weak_tf`** (*random crop* $128^3$ dengan `ps_init = patch_size` + `MirrorTransform`, tanpa rotasi/scaling/intensitas) sesuai §3.1 hlm. 6 paper asli. Urutan aktual di `nnUNetTrainerADMT.py`: (1) CCM dijalankan dulu pada `u_weak` tanpa gradien (`q_t1`, `q_t2`, `q_s` semuanya dievaluasi pada `u_weak` agar perbandingan entropi biner Shannon per kanal adil), lalu proyeksi *bottom-up* dan `conf_mask = (max(q, 1-q) >= 0,75) & (~changed)` (menonaktifkan kanal yang berubah nilai akibat proyeksi); (2) RPA ($T_{\max} = 125$ iter) menerapkan $A_1$ (augmentasi intensitas CT grayscale) atau $A_2$ (CutMix 3D serempak pada `(u_weak, q_target, conf_mask)`); (3) *student* melakukan *forward* bergradien pada `u_strong` dengan bobot $\lambda_u = 2{,}0$ dan *loss* `Dice + BCE`.
- **`S-CPS` (Debat 3 terkunci):** Input `tr_tf` **identik** masuk ke jaringan A & B (**tanpa derau Gaussian tambahan**), $L_{\text{cps}} = L_{\text{cps}}^l + L_{\text{cps}}^u$ (**tanpa faktor `0,5`**, menggunakan `Dice + BCE`), proyeksi *bottom-up* (`> 0,5`), dan ramp **linear** $\lambda: 0 \to 0{,}5$ hingga epoch 200 lalu konstan sesuai Huang Y. dkk. (2022) hlm. 5. Evaluasi memakai jaringan A.
- **Logging diagnostik per epoch** di trainer *online*: `sup_loss`, `unsup_loss`, `weighted_unsup`, proporsi pseudo-positif per region, proporsi `conf_mask` & kanal berubah proyeksi, *disagreement* antar-teacher/jaringan, dan frekuensi pelanggaran hierarki mentah.

### 3.7 Protokol evaluasi, hierarki *endpoint*, gerbang teknis, dan cadangan

- **Hierarki *endpoint* (dikunci sebelum membuka 74 CT uji):**
  1. **Primer (1 hipotesis utama):** $\Delta\text{Dice tumor}(\text{S-PLstab} - \text{S-PLrand})$. Untuk tiap pasien $i \in \{1,\dots,74\}$, hitung $d_i = \frac{1}{3}\sum_{s=1}^{3}(\text{Dice}_{i,s}^{\text{PLstab}} - \text{Dice}_{i,s}^{\text{PLrand}})$, lalu *paired patient-level bootstrap* **10.000×** (IK persentil 95% dua sisi). Laporkan juga hasil tiap subset & rentangnya. *(IK mencerminkan ketidakpastian antar-pasien bersyarat pada 3 subset & model terlatih; tidak menangkap varians run-to-run penuh).*
  2. **Sekunder utama (5 perbandingan, koreksi Holm $\alpha = 0{,}05$ via uji permutasi berpasangan dua sisi):** $\Delta\text{Dice tumor}$ untuk `S-PL`, `S-PLstab`, `S-BCP`, `S-AD-MT`, dan `S-CPS` masing-masing terhadap `S-10` (`S-PLrand` tidak masuk famili ini; bila kontinjensi GPU memindahkan `S-AD-MT` ke eksploratif 1 *seed*, famili Holm menjadi $m = 4$), disertai pelaporan konsistensi arah pada 3/3 subset.
  3. **Pendukung:** Dice massa & ginjal+massa (konvensi tegas: bila prediksi tumor kosong sementara GT ada → Dice = 0), **NSD** dengan toleransi presisi penuh resmi KiTS23 (**ginjal+massa = 1,0331 mm, massa = 1,1329 mm, tumor = 1,1498 mm**), **galat absolut volume tumor (mL)** di grid CT asli, dan *gap closed* $= (S_x - S_{10}) / (S_{100} - S_{10})$.
  4. **Eksploratif:** metrik kista terpisah (Dice pada CT berkista + *false-positive rate* pada CT tanpa kista), stratifikasi diameter bola ekuivalen ($d \le 4$, $4\text{–}7$, $>7\text{ cm}$), korelasi & *partial Spearman* $s_i$ vs Dice (diagnostik pra-training hanya di **73 CT validasi** tanpa mengubah/menghentikan `S-PLstab`; analisis GT 308 CT hanya retrospektif), serta proporsi mask tumor kosong pada CT terpilih vs terbuang.
- **Gerbang teknis sebelum antrian penuh:** (1) *smoke test* end-to-end CPU + 1× GPU termasuk *resume* (*fail-fast* bila sidecar `.teacher`/`.admt`/`.b` hilang); (2) benchmark GPU 5–10 epoch pada $128^3$ untuk mengukur median detik/epoch & *peak VRAM* `S-BCP`, `S-AD-MT`, `S-CPS`; (3) audit normalisasi HU CPU (`audit_norm_stats.py` — **sudah selesai 2026-12-20**).
- **Skenario cadangan** (hanya setelah seluruh 8 skenario inti selesai): (1) `S-PLstab` 2-Tahap (relabeling 154 CT sulit tanpa Cutout SDA); (2) `S-DyCON` (CVPR 2025, modul UnCL); (3) ablasi `fg=0.0` vs *oversampling* bawaan dipandu $M_{i3}$ pada 1 *seed* `S-AD-MT`; (4) `ResEnc M` cross-check (MICCAI 2024, *seed* 42).

### 3.8 Komputasi, kontinjensi GPU, dan data eksternal

- **Benchmark terukur (studi awal 2026-12-10, RTX 5090, `Dataset502`):** `nnUNetTrainerBenchmark_5epochs` median **19,1 detik/epoch**; training `2_25persen` 500 ep selesai 3,25 jam, `1b_100persen_500ep` selesai 3,79 jam. Target operasional metode *online*: < 24 jam/run (≤ 140 detik/epoch), wajib diverifikasi benchmark 5–10 epoch sebelum membuka seluruh antrian.
- **Rencana kontinjensi GPU:** Jika benchmark melampaui target atau `S-CPS` OOM di 32 GB: (1) **jangan mengurangi 3 *seed* `S-PLrand`**; (2) bila perlu memangkas jam GPU, pindahkan `S-AD-MT` menjadi analisis **eksploratif 1 *seed*** dan ubah famili Holm menjadi $m = 4$; (3) bila `S-CPS` OOM, prioritaskan *gradient checkpointing* (hindari mengubah ukuran *micro-batch* karena memengaruhi *batch Dice*).
- **RCC-AID & RSUA:** RCC-AID telah dihapus dari proposal sejak v2 (2026-12-15) agar fokus pada KiTS23. Data RSUA (`../RSUA/`, 10 CT) tetap bersifat opsional non-inti (tergantung izin etik).

### 3.9 Keputusan terbuka yang masih tersisa (per 2026-12-20)

1. Pengisian placeholder Lembar Pengesahan / *Approval Sheet* (nama kopembimbing bila ada & penguji) serta pengecekan format `ABSTRAK`/`Tabel J.1` terhadap pedoman EF234702 ITS.
2. Konfirmasi akhir pembimbing atas Proposal v3/v4, judul akhir, dan tenggat TA.
3. Verifikasi daftar editor pustaka `Amin dkk. (2017)` (AJCC) dan status publikasi final `Li & Qin (ICML 2026)` vs preprint.
4. Status izin etik data primer RSUA (opsional, bukan syarat inti).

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
| FLARE22 | seleksi stabilitas +0,004 mean DSC (organ; Huang Z. 2022 Gbr. 3, terverifikasi 2026-12-19); 3D-CPS +0,017 | makalah FLARE22 |
| LiTS 10% label, tumor | supervised 33,7 → Mean Teacher 35,8, CPS 35,0 | arXiv 2508.04044 |
| Dynamic Resolution Network (KiTS23) | +1,2% ginjal, +3,9% tumor+kista, +4,9% tumor vs nnU-Net | Springer |
| Perkiraan Cowork untuk TA ini (bukan hasil) | S4: ginjal+massa 0,95–0,96; massa 0,78–0,84; tumor 0,73–0,80; S1 beberapa poin di bawahnya | laporan 21 Nov |

Angka absolut TA ini tidak dibandingkan langsung dengan leaderboard karena split dan data test berbeda.

### 4.1 Metode SSL 2024–2026 [lokal, dicek dari PDF arXiv 2026-12-19]

Halaman = halaman PDF arXiv yang diunduh. PDF tabel di bawah belum disalin ke `paper/` (sedangkan `Zhao2024_AD-MT.pdf`, ECCV 2024 / `arXiv:2311.17325v2`, sudah disalin dan diverifikasi di `paper/4_meanteacher_cps/` pada 2026-12-20).

| Metode | Versi dicek | Data | Angka / temuan kunci | Relevansi untuk TA |
|---|---|---|---|---|
| ABD (Chi dkk., CVPR 2024, hlm. 4070–4080) | arXiv 2405.00378v1 | ACDC (MRI jantung, 2D), PROMISE12 (2D) | ACDC 10% (7 kasus): U-Net 79,41 → ABD(BCP) 89,81; 100% 91,44; BCP 88,84 (Tabel 1, hlm. 7) | 2D MRI, bukan CT 3D dan tidak di nnU-Net |
| AllSpark (Wang dkk., CVPR 2024, hlm. 3627–3636) | arXiv 2403.01818v3 | Pascal VOC, Cityscapes, COCO (hlm. 5) | transformer (SegFormer) | citra alami, bukan medis |
| UniMatch V2 (Yang dkk., TPAMI 2025, 47(4), 3031–3048) | arXiv 2410.10777v2 | Pascal, Cityscapes, ADE20K | ganti encoder ResNet ke DINOv2 memberi kenaikan lebih besar daripada desain metode (abstrak, hlm. 1) | citra alami 2D |
| SemiSAM+ (Zhang dkk., Medical Image Analysis 2025) | arXiv 2502.20749v1 | LA (MRI), BraTS19 (MRI), PET jantung in-house (Tabel 1, hlm. 7) | SAM-Med3D sebagai generalist; label sangat sedikit (1–5 kasus) | keterbatasan sendiri: hanya segmentasi satu target (hlm. 14); KiTS23 punya 3 region hierarkis |
| DINO-Mix (Liu & Sun, AAAI 2026) | arXiv 2602.07819v1 | Synapse 20% label, AMOS 5% label (CT multi-organ) | Synapse: rata-rata Dice 62,73 vs metode terbaik sebelumnya 53,81 (hlm. 6); teacher DINOv3 2D per irisan | CT abdomen dan ketidakseimbangan kelas; organ, bukan tumor |
| Li & Qin (ICML 2026, PMLR 306) | arXiv 2605.25561v1 | LA, Pancreas-CT, BraTS2019; VNet | hasil SSL 3D sering terlalu optimistis: satu run + checkpoint terbaik. Usul: beberapa run, laporkan checkpoint terbaik dan terakhir (hlm. 2, 5, 8) | mendukung rancangan TA: 3 seed dan checkpoint akhir |
| ExiST (Rahman dkk., arXiv Nov 2026, preprint) | arXiv 2611.23581v1 | Synapse 20%, AMOS 5% (protokol DHC) | "pseudo-label extinction": teacher melewatkan organ kecil, semua voxelnya diberi label background dengan yakin, student makin tidak melihat organ itu (hlm. 1). Synapse 77,13 vs DCA 73,20 (hlm. 6) | sangat dekat dengan pertanyaan bias ukuran (§6 HANDOVER): tumor kecil yang terlewat mendapat F = 0, u = inf |
| MTAN (Sun dkk., J X-Ray Sci Technol 2023, 31(6), 1295–1313) | abstrak PubMed 37718833 | KiTS19, KiTS21 | Mean Teacher + AN-Net: segmentasi ginjal, tumor, dan kista. KiTS21: 0,977 / 0,886 / 0,861 / 0,759 | **bertentangan dengan klaim v2** (`content_bab2.py:49-53, 143`) bahwa SSL di KiTS19 hanya menilai ginjal. Rasio label tidak ada di abstrak (PDF berbayar) |

Kandidat celah [usulan, belum masuk proposal; Cathleen minta dicatat dulu 2026-12-19]:

1. Belum ditemukan SSL pada KiTS23 dengan label terbatas yang memakai data tanpa label saat pelatihan. Krenzer hanya pretraining; MTAN memakai KiTS19/KiTS21.
2. Belum ditemukan perbandingan pseudo-label, MT, dan CPS dalam satu kerangka nnU-Net untuk tumor dan kista ginjal. MTAN hanya MT dengan AN-Net.
3. Seleksi pseudo-label per CT berbasis ketidakpastian belum diuji untuk lesi CT 3D. ST++ = citra 2D alami; FLARE23 mencatat pseudo-label lesi lemah.
4. Bias ukuran pada seleksi pseudo-label lesi belum dikaji. ExiST (preprint) membahas organ kecil yang hilang dari pseudo-label, bukan tumor.
5. Metode 2024–2026 diuji pada 2D/MRI/organ CT dan sering satu target (SemiSAM+). Kelas hierarkis seperti KiTS23 jarang diuji.
6. Protokol evaluasi: Li & Qin 2026 mengkritik satu run + checkpoint terbaik. TA ini memakai 3 subset label, checkpoint akhir, dan bootstrap berpasangan.

Kesimpulan [usulan]: metode TA (pseudo-label, MT, CPS, seleksi per CT) bukan SOTA. Metode 2024–2026 kebanyakan diuji pada 2D, MRI, citra alami, atau organ CT, dan banyak yang memakai foundation model (DINOv2/v3, SAM-Med3D). Belum ditemukan metode 2024–2026 yang diuji pada tumor ginjal KiTS23 dengan label terbatas selain Krenzer (pretraining).

## 5. Sumber

PDF dan peta bacaan (paper untuk bagian apa, mana penelitian sebelumnya): `paper/README.md`. Tidak ada PDF (berbayar atau bukan paper): MTAN (Sun dkk. 2023, https://doi.org/10.3233/XST-230133), Dynamic Resolution Network (Liu & Han, https://link.springer.com/chapter/10.1007/978-3-031-54806-2_3), nnU-Net versi Nature Methods 2021 (versi arXiv ada di `paper/`).

Tautan lain: halaman KiTS23 https://kits-challenge.org/kits23/ · statistik label (sekunder) https://github.com/openmedlab/Awesome-Medical-Dataset/blob/main/resources/KiTS23.md · dokumentasi nnU-Net v2 https://github.com/MIC-DKFZ/nnUNet · SSL4MIS (kode, MIT) https://github.com/HiLab-git/SSL4MIS · kode ST++ https://github.com/LiheYoung/ST-PlusPlus · kode UA-MT https://github.com/yulequan/UA-MT · CLAIM 2024 https://pubs.rsna.org/doi/10.1148/ryai.240300.

## 6. Fakta teknis nnU-Net yang dipakai

- 1 epoch nnU-Net = 250 iterasi latih + 50 iterasi validasi (tanpa update). Default 1000 epoch = 250.000 iterasi = 500.000 patch (batch 2). Waktu ∝ jumlah iterasi × biaya per iterasi; tidak bergantung pada jumlah CT. `nnUNetTrainer_500epochs` = ½, `_250epochs` = ¼ waktu (ada di `variants/training_length`, dicek sesi Cowork di nnU-Net 2.8.1).
- Satu angka waktu = satu fold. Rancangan ini memakai satu split tetap, 5 fold tidak wajib.
- nnU-Net tidak deterministik: tulis "pelatihan ulang", bukan "seed". Split harus per pasien.
- Cascade nnU-Net lebih berat, bukan hemat komputasi; tidak dipakai.
- Konvensi *loss* nnU-Net (Opsi A): implementasi baku menghilangkan konstanta `1` pada Dice loss sehingga `L_BCE - Dice` bernilai negatif menuju `-1,0` pada log pelatihan dan W&B tanpa mengubah gradien optimasi.

## 7. Riwayat rencana dan sesi

| Tanggal | Peristiwa |
|---|---|
| 2026-11-21 | Sesi Cowork (`session_011TnHajTmiDFNjMufSB6z4b`, remote; transkrip tidak bisa dibaca): ringkasan dan laporan perubahan arah ke semi-supervised KiTS23 |
| 2026-11-22 | Cowork: diagram alur FLARE22 dan rancangan S1/S2/S4 |
| 2026-11-26 | Cowork: rencana Plan A–F, detail Mean Teacher dan pseudo-label, presentasi |
| 2026-11-27 | Cowork: seleksi pseudo-label per CT (S2+, S2-acak); diagram Mean Teacher, CPS, pseudo-label |
| 2026-11-28 | Cathleen menempel skenario baru (Baseline, Pseudolabel, Mean Teacher, CPS). Sesi Claude Code `98915d03`: baca dokumen Cowork, cek data KiTS23, buat `1NEW` |
| 2026-11-29 | Fokus `1NEW` dipersempit ke rencana baru; dibuat `paper/`, `code/`, `results/`. Cathleen: hanya S2 dan S2+ (tanpa S2-acak); minta kode latih 100% (1000 dan 500 epoch) dan 25% (500 epoch) dengan nnU-Net terbaru, kode inferensi semua data, dan folder `dataset/` (KiTS23 + RCC-AID). Folder lama dipindah ke `archived/`. Trainer Mean Teacher dan CPS, smoke test lulus. Diskusi RCC-AID → diputuskan: eksperimen KiTS23 saja, RCC-AID uji eksternal opsional; RSUA tetap uji eksternal klinis opsional |
| 2026-12-10 s.d. 12-12 | Studi awal di RTX 5090 (`kits23-ssl`): benchmark 19,1 s/ep; `1b_100persen_500ep` & `2_25persen` selesai; celah 25%→100% kecil (+0,016 tumor) sehingga bimbingan menetapkan lengan 10% (34 CT, 3 subset beririsan: seed `42`, `8760`, `432`); `prep_reuse.py` hemat disk dibuat |
| 2026-12-13 s.d. 12-15 | Draf Proposal v1 (`../proposal_v1_20261213/`) & v2 (`../proposal_v2_20261215/`); RCC-AID dikeluarkan dari proposal |
| 2026-12-19 | Cek 7 PDF SSL 2024–2026 + abstrak MTAN (`knowledge.md` §4.1); finalisasi `../rancangan_skenario_baru.md` setelah 2 putaran review Claude Opus 5.5 & Codex Astra 6.3 (8 skenario inti + `S-100 1000ep`, `S-PLstab`, `S-PLrand` 3 seed, `PLBalanced` 1:1, `S-BCP`, `S-AD-MT`, `S-CPS`, proyeksi *bottom-up*, oversampling 50% seragam, hierarki endpoint primer + 5 sekunder Holm) |
| 2026-12-20 | (1) Branch `new` commit `27fd94b` mengimplementasikan seluruh metodologi SSL final dan lulus 100% uji modul + `smoke_test.py` CPU. (2) Audit normalisasi HU nyata (`audit_norm_stats.json`) selesai di Colab L4 (`Dataset502`: mean 104,71, std 75,45, p0,5 −58,00, p99,5 316,00 HU; `|Δmean| ≤ 3,62 HU` lintas 3 seed). (3) Training `2_10persen` berjalan di Colab Pro L4 (W&B `jeremymattathiasmboe-ai-research/kits23-new`). (4) Draf Proposal v3 (`../proposal_v3_20261219/`, 40 hlm., direview Codex; perbaikan angka AD-MT Pancreas 20%: 82,61 vs BCP 82,91) dan daftar perbaikan v4 (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`, 15 temuan) selesai disusun. (5) `Zhao2024_AD-MT.pdf` (`arXiv:2311.17325v2`, ECCV 2024) disalin ke `paper/4_meanteacher_cps/` dan dokumentasi repo disinkronkan |

## 8. Naskah TA (.docx)

- Draf aktif: Proposal v3 (`../proposal_v3_20261219/Proposal_TA_Cathleen_Gracia_v3_20261219.docx`, 40 halaman) dan daftar perbaikan menuju v4 (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`, 15 temuan: 5 kritis/teknis, 5 penting, 5 visual/diagram).
- Mengikuti templat EF234702 ITS; bangun dari skrip sumber / file hidup, bukan salinan lama.
- Klaim efek yang belum terbukti pada eksperimen baru wajib ditulis sebagai hipotesis (aturan §0).
