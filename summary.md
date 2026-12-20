# Ringkasan TA (versi mudah dibaca)

Terakhir diperbarui: 20 Desember 2026.
Detail lengkap, audit angka, dan sumber: `knowledge.md`. Kemajuan harian: `progress.md`. Peta bacaan: `paper/README.md`. Acuan rancangan final: `../rancangan_skenario_baru.md`.

---

## 1. TA ini tentang apa?

Menggambar batas ginjal, tumor, dan kista pada CT 3D membutuhkan waktu lama dan keahlian klinis karena harus dilakukan irisan demi irisan. Penelitian ini menguji seberapa jauh metode pembelajaran semi-supervised (*offline* maupun *online*) pada kerangka tulang punggung tunggal **nnU-Net v2.8.1 (`3d_fullres`, *region-based*)** dapat membantu ketika hanya **10% data latih** yang berlabel:

> Dengan hanya **34 CT berlabel (10%)** dan **308 CT tanpa label**, apakah seleksi pseudo-label berbasis stabilitas *checkpoint* (**`S-PLstab`**) menghasilkan performa segmentasi tumor yang lebih baik dibandingkan seleksi acak berjumlah sama (**`S-PLrand`**), serta bagaimana perbandingan metode *offline* dan *online* (`S-PL`, `S-PLstab`, `S-BCP`, `S-AD-MT`, `S-CPS`) terhadap baseline **`S-10`** dan batas atas **`S-100`**?

Seluruh efek di atas merupakan **hipotesis yang akan diuji secara empiris** pada 74 CT uji internal yang tetap dikunci hingga seluruh model selesai dilatih.

---

## 2. Data, Pembagian, dan Audit Normalisasi

| Hal | Nilai (terverifikasi lokal) |
|---|---|
| Dataset | KiTS23 publik: **489 CT**; seluruhnya bertumor (489/489), **248 CT** berkista (`dataset/case_stats.csv`, 2026-11-29). Eksperimen hanya memakai KiTS23 (RCC-AID telah dikeluarkan dari proposal). |
| Pembagian utama | **342 latih / 73 validasi / 74 uji internal** per pasien (`splits/split.json`). **74 CT uji dikunci** hingga evaluasi akhir. |
| Lengan utama (10% label) | **34 CT berlabel + 308 CT tanpa label**, diulang pada **3 subset beririsan** (*seed* `42`, `8760`, `432`; diambil terstratifikasi dari 86 CT studi pendahuluan 25%; irisan 32,35%–41,18%, 70 CT unik, 4 CT muncul di ketiga subset). |
| Tulang punggung tunggal | `nnU-Net v2.8.1`, `3d_fullres`, 3 region hierarkis ($T \subseteq M \subseteq KM$), *patch* $128^3$, *plans* bersama `Dataset502`, evaluasi `checkpoint_final` + TTA. |
| Audit normalisasi HU | Terverifikasi di Colab L4 (`audit_norm_stats.json`, 2026-12-20): *plans* `Dataset502` memiliki `mean = 104,71`, `std = 75,45`, `p0,5 = −58,00`, `p99,5 = 316,00` HU. Selisih terhadap 34 CT berlabel per *seed* sangat kecil (`|Δmean| ≤ 3,62` HU: seed `42` `Δmean −0,02 / Δstd +5,22`; seed `8760` `Δmean +3,62 / Δstd +3,00`; seed `432` `Δmean −2,21 / Δstd +8,09` HU). |

---

## 3. Skenario Inti (8 Skenario — 500 Epoch) + 1 Referensi Sensitivitas (1000 Epoch)

| No | Kode | Keluarga | Cara Kerja Singkat | Subset |
|---|---|---|---|---|
| 0 | **`S-100 (1000ep)`** | Referensi sensitivitas | 342 CT berlabel, 1000 epoch (default nnU-Net; referensi sensitivitas, bukan gerbang keputusan 500 epoch). | Semua (1×) |
| 1 | **`S-100`** | Batas atas *supervised* | 342 CT berlabel, 500 epoch. | Semua (1×) |
| 2 | **`S-10`** | Baseline 10% & *teacher* | 34 CT berlabel, 500 epoch; menyimpan 3 *checkpoint* (`167`, `333`, `500`) untuk seluruh metode turunan per *seed*. | `42`, `8760`, `432` |
| 3 | **`S-PL`** | *Offline Self-Training* | 34 GT + seluruh **308 pseudo-label** ($M_{i3}$ dari `S-10` baru), rasio *sampling* seimbang GT:Pseudo = 1:1 (`PLBalanced`). | `42`, `8760`, `432` |
| 4 | **`S-PLstab`** | *Offline Selective* (adaptasi ST++ Tahap 1) | Memilih **top 50% (154 CT)** dengan skor stabilitas 3 region tertinggi antar 3 *checkpoint* `S-10` (`167`/`333`/`500`), tanpa Tahap 2 *relabeling* & tanpa Cutout SDA; dilatih dengan `PLBalanced` 1:1. | `42`, `8760`, `432` |
| 5 | **`S-PLrand`** | Kontrol acak 50% | 34 GT + **154 pseudo-label acak** ($M_{i3}$ dari `S-10` baru), `PLBalanced` 1:1. Wajib 3 *seed* untuk memisahkan efek seleksi stabilitas dari efek pengurangan jumlah data. | `42`, `8760`, `432` |
| 6 | **`S-BCP`** | *Online Teacher–Student* (*Copy-Paste*) | Pretraining wajib dari `S-10` *seed* sama (1000 epoch optimasi efektif); 1 *student* + 1 *EMA teacher* ($\alpha = 0{,}99$); *copy-paste* 3D dua arah kotak acak ($\beta = 2/3 \Rightarrow 85^3$), `tr_tf` seragam di kedua cabang (mencegah *intensity seam shortcut*), tanpa LCC, proyeksi hierarki *bottom-up*. | `42`, `8760`, `432` |
| 7 | **`S-AD-MT`** | *Online Multi-Teacher* | Dari bobot acak; 1 *student* + 2 *EMA teacher* ($\alpha = 0{,}99$); *Random Periodic Alternate* (RPA, $T_{\max}=125$ iter: augmentasi intensitas $A_1$ vs 3D CutMix $A_2$) + *Conflict & Confidence-based Merging* (CCM, $\tau_c = 0{,}75$, $\lambda_u = 2{,}0$), `weak_tf` pada cabang *unlabeled*, proyeksi *bottom-up* + `conf_mask` konservatif (`conf & ~changed`). | `42`, `8760`, `432` |
| 8 | **`S-CPS`** | *Online Cross-Supervision* | Dari bobot acak; 2 jaringan A & B (inisialisasi berbeda) menerima input `tr_tf` identik **tanpa derau tambahan**; saling menyupervisi dengan *loss* `Dice + BCE` ($L_{\text{cps}} = L_{\text{cps}}^l + L_{\text{cps}}^u$) + proyeksi *bottom-up*, ramp **linear** $\lambda: 0 \to 0{,}5$ (epoch 0–200), evaluasi jaringan A. | `42`, `8760`, `432` |

### Aturan Kontrol Kesetaraan Antar-Skenario
- **Oversampling *foreground* seragam (50% = 1 dari 2 *patch* bawaan nnU-Net):** berlaku sama di semua skenario. Pada trainer *online* (2 *patch* berlabel + 2 *patch* tanpa label per iterasi), lokasi *crop* tanpa label dipandu oleh `class_locations` dari $M_{i3}$, sedangkan label pseudo *unlabeled* dibuang total di `_PairedLoader` sebelum masuk ke trainer.
- **Proyeksi hierarki *bottom-up* ($T \subseteq M \subseteq KM$):** diterapkan setelah ambang keras `> 0,5` pada seluruh trainer *online* agar pseudo-label konsisten dengan struktur anatomi KiTS23.
- **Eksposur GT seimbang (*offline*):** `nnUNetTrainer_500epochs_PLBalanced` menyetarakan eksposur GT pada `S-PL`, `S-PLstab`, dan `S-PLrand` menjadi **1,00 *patch* GT/iterasi** (125.000 *patch* GT/run).

---

## 4. Cara Menilai Hasil & Protokol Statistik (Dikunci Sebelum 74 CT Uji Dibuka)

1. **Endpoint Primer (1 hipotesis utama):** $\Delta\text{Dice tumor}(\text{S-PLstab} - \text{S-PLrand})$ rata-rata lintas 3 subset per pasien pada 74 CT uji, dinilai dengan *paired patient-level bootstrap* **10.000×** (interval kepercayaan persentil 95% dua sisi) beserta rentang tiap subset.
2. **Endpoint Sekunder Utama (5 perbandingan, koreksi Holm $\alpha = 0{,}05$ via uji permutasi berpasangan dua sisi):** $\Delta\text{Dice tumor}$ masing-masing untuk `S-PL`, `S-PLstab`, `S-BCP`, `S-AD-MT`, dan `S-CPS` terhadap `S-10` (jika kontinjensi GPU memindahkan `S-AD-MT` ke eksploratif 1 *seed*, famili Holm menjadi $m = 4$).
3. **Metrik Pendukung:** Dice massa & ginjal+massa (prediksi tumor kosong saat GT ada → Dice = 0), **NSD** toleransi resmi KiTS23 (**ginjal+massa = 1,0331 mm, massa = 1,1329 mm, tumor = 1,1498 mm**), galat absolut volume tumor (mL), dan *gap closed*.
4. **Analisis Eksploratif:** metrik kista terpisah (Dice pada CT berkista + *false-positive rate* pada CT tanpa kista), stratifikasi diameter bola ekuivalen ($d \le 4$, $4\text{–}7$, $>7\text{ cm}$), korelasi & *partial Spearman* skor stabilitas $s_i$ vs Dice (diagnostik pra-training hanya di 73 CT val; analisis GT 308 CT retrospektif), serta proporsi mask tumor kosong pada CT terpilih vs terbuang.

---

## 5. Status Sekarang (per 20 Desember 2026)

- **Sudah selesai:**
  - Rancangan metodologi final terkunci (`../rancangan_skenario_baru.md`) setelah 2 putaran review.
  - Implementasi kode seluruh metode baru (`PLstab`, `PLBalanced`, `S-BCP`, `S-AD-MT`, `S-CPS`, `audit_norm_stats.py`) pada branch `new` commit `27fd94b`, **lulus 100% uji modul + `smoke_test.py` CPU**.
  - **Audit normalisasi HU nyata** (`audit_norm_stats.json`) selesai di Colab L4.
  - Draf **Proposal v3** (`../proposal_v3_20261219/Proposal_TA_Cathleen_Gracia_v3_20261219.docx`, 40 hlm.) dan **daftar perbaikan v4** (`../proposal_v4_review/daftar_perbaikan_proposal_v4.md`, 15 temuan) telah disusun.
  - Arsip PDF `Zhao2024_AD-MT.pdf` (`arXiv:2311.17325v2`, ECCV 2024) tersimpan dan terverifikasi di `paper/4_meanteacher_cps/`.
- **Sedang berjalan:**
  - Training **`2_10persen`** (*teacher* `S-10` baru dengan 3 *checkpoint* `167`/`333`/`500`) di **Colab Pro L4** dengan pelacakan W&B `jeremymattathiasmboe-ai-research/kits23-new`.
- **Belum dikerjakan:**
  - Penyelesaian 3 *seed* `S-10` baru, inferensi 3 *checkpoint* ST++, benchmark GPU 5–10 epoch (`S-BCP`, `S-AD-MT`, `S-CPS`), serta antrian penuh eksperimen inti.
  - Penerapan 15 temuan perbaikan Proposal v4 dan pengisian placeholder kopembimbing/penguji.
  - Evaluasi akhir pada **74 CT uji internal** (tetap dikunci sampai seluruh model final selesai).

---

## 6. Kamus Kecil

- **Pseudo-label:** label segmentasi hasil prediksi model (*teacher*), bukan anotasi manual radiolog.
- **Semi-supervised (SSL):** pelatihan yang menggabungkan sedikit CT berlabel (34 CT) dan banyak CT tanpa label (308 CT).
- **nnU-Net:** kerangka segmentasi medis 3D terstandar yang mengonfigurasi arsitektur dan pra-pemrosesan secara otomatis; tulang punggung tunggal TA ini.
- **Proyeksi hierarki *bottom-up*:** aturan pasca-ambang yang menjamin setiap voxel tumor juga termasuk massa, dan setiap massa termasuk ginjal+massa ($T \subseteq M \subseteq KM$).
- **`PLBalanced` (1:1):** skema *sampling* pada metode *offline* agar rata-rata 50% *patch* berasal dari 34 CT label asli dan 50% dari CT pseudo-label tanpa duplikasi file.
- **Bootstrap berpasangan:** pengulangan pengambilan sampel acak pasien uji (10.000×) untuk membentuk interval kepercayaan 95% dari selisih performa antar-metode.
- **Gap closed:** persentase selisih performa antara batas bawah (`S-10`) dan batas atas (`S-100`) yang berhasil ditutup oleh suatu metode SSL.

---

## 7. Isi Folder `proposal-tugas-akhir`

| Path | Isi |
|---|---|
| `knowledge.md`, `progress.md`, `summary.md` | Pusat pengetahuan teknis, log kemajuan harian, dan ringkasan mudah dibaca |
| `paper/` | 34 file PDF (33 judul unik) per topik + `paper/README.md` |
| `dataset/` | Dataset CT & label terstandar (`image/`, `segmentation/`, `manifest.csv`, `case_stats.csv`) |
| `code/` | Kode implementasi branch `new` (commit `27fd94b`) per skenario & `common/` |
| `splits/` | `split.json` (342/73/74) dan subset berlabel (`labeled_10*.json`, `labeled_25.json`) |
| `results/` | Folder artefak hasil run per skenario (`results/README.md`) |
