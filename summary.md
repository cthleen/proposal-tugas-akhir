# Ringkasan TA (versi mudah dibaca)

Terakhir diperbarui: 29 November 2026.
Detail lengkap dan sumber: `knowledge.md`. Kemajuan: `progress.md`. Paper: `paper/README.md`.

---

## 1. TA ini tentang apa?

Menggambar batas ginjal, tumor, dan kista di CT 3D itu mahal dan lama, karena harus dikerjakan slice demi slice oleh tenaga ahli. Pertanyaannya:

> Kalau hanya sebagian kecil CT (25%) yang punya label, seberapa banyak CT **tanpa label** bisa membantu model, dan seberapa dekat hasilnya dengan model yang dilatih dengan **semua** label?

Cara mengujinya: pakai dataset publik KiTS23 (489 CT, labelnya lengkap). Label 75% CT sengaja "disembunyikan", lalu beberapa cara memakai CT tanpa label dibandingkan. Karena label aslinya sebenarnya ada, hasil tiap cara bisa dinilai dengan adil.

## 2. Data

| Hal | Nilai |
|---|---|
| Dataset | KiTS23, 489 CT. Semua punya tumor, 248 punya kista (dicek di data lokal) |
| Pembagian | 342 latih / 73 validasi / 74 uji, per pasien |
| Label terbatas | 86 CT berlabel (25% dari data latih), 256 CT dianggap tanpa label |
| Data uji | Tidak disentuh sampai semua pengaturan terkunci |

## 3. Skenario yang dibandingkan

| Folder | Apa yang dilakukan | Untuk menjawab apa |
|---|---|---|
| `2_25persen` (S1) | Latih dengan 86 CT berlabel saja | Batas bawah: hasil tanpa bantuan CT tanpa label |
| `1a_100persen_1000ep`, `1b_100persen_500ep` (S4) | Latih dengan semua 342 CT berlabel, 1000 dan 500 epoch | Batas atas: hasil bila semua label ada; apakah 500 epoch cukup |
| `3a_pseudolabel_semua` (S2) | S1 menebak label 256 CT lain (pseudo-label); latih ulang dengan 86 label asli + 256 tebakan | Apakah tebakan model sendiri membantu? |
| `3b_pseudolabel_yakin` (S2+) | Sama seperti S2, tetapi hanya 128 CT yang tebakannya paling meyakinkan (50%) | Apakah memilih tebakan yang yakin lebih baik? |
| `4_meanteacher` (S3) | Dua model: murid dan guru | Apakah cara "online" lebih baik dari pseudo-label? |
| `5_cps` | Dua model saling mengajari | Sama seperti di atas |

Catatan: di rencana 26 November, Mean Teacher dan CPS masih opsional; di teks terbaru kamu keduanya masuk sebagai skenario. Ini perlu diputuskan.

### Alur pseudo-label

![Alur pseudo-label](../2410/new/diagram_pseudolabel_s1_s2_s2plus.png)

(Diagram ini masih menggambar jalur S2-acak di kanan; jalur itu sudah dikeluarkan dari rencana.)

**Cara memilih CT yang "yakin" (S2+).** Model S1 tidak hanya menebak "ini ginjal/tumor", tetapi juga memberi tingkat keyakinan (probabilitas) di tiap voxel. Voxel dengan probabilitas di tengah (antara 0,1 dan 0,9) berarti model ragu. Untuk tiap CT dihitung seberapa besar bagian lesi yang diprediksi dengan ragu. CT dengan bagian ragu paling kecil dianggap paling bisa dipercaya, dan 50% teratas dipakai. Bila S1 sama sekali tidak menemukan tumor di sebuah CT, CT itu dianggap paling tidak bisa dipercaya, karena setiap CT di KiTS23 pasti punya tumor.

Sebelum eksperimen, skor ini dicek di data validasi: apakah CT yang diprediksi "ragu" memang punya Dice lebih rendah? Kalau tidak, skornya tidak berguna, dan itu pun tetap dilaporkan.

### Mean Teacher dan CPS dengan kata sederhana

![Mean Teacher](../2410/new/diagram_mt_simple.png)

**Mean Teacher.** Ada **murid** dan **guru** (guru = rata-rata bergerak dari murid: 99% guru lama + 1% murid baru). Tiap langkah, murid belajar dari 2 patch berlabel (dibandingkan dengan label asli) dan dari 2 patch tanpa label (prediksinya harus mirip dengan prediksi guru). Jadi murid dilatih agar hasilnya **benar** dan **stabil**.

![CPS](../2410/new/diagram_cps_simple.png)

**CPS.** Dua model dengan bobot awal berbeda. Pada patch tanpa label, tebakan model A dipakai sebagai "kunci jawaban" untuk model B, dan sebaliknya. Pengaruh tebakan lawan dinaikkan pelan-pelan dari 0 (nilai akhir 0,5 menurut catatanmu; belum dicek ke paper aslinya).

## 4. Cara menilai hasil

- **Dice** dan **Surface Dice (NSD)**: seberapa mirip hasil model dengan label asli (tumpang tindih dan ketepatan batas), untuk tiga kelompok: ginjal + massa, massa (tumor + kista), dan tumor.
- **Galat volume tumor** (mL): selisih volume tumor hasil model dengan volume sebenarnya.
- **Dice kista** dan jumlah kista palsu: dilaporkan terpisah, karena kista sulit dan nilainya bervariasi antar penelitian.
- **Gap closed** = (hasil skenario − S1) / (S4 − S1). Contoh fiktif: S1 = 70, S4 = 80, S2 = 76, maka S2 menutup 60% selisih antara batas bawah dan batas atas.
- Ketidakpastian dihitung dengan bootstrap per pasien (interval kepercayaan 95%).

## 5. Kapan dianggap berhasil? (usulan, perlu disepakati dengan pembimbing)

- Gap closed minimal 50% pada massa atau tumor, **atau**
- Dice tumor S2 minimal 95% dari S4 dengan galat volume yang sebanding.
- Kalau hasilnya negatif (S2 tidak lebih baik dari S1), tetap dilaporkan sebagai temuan, disertai analisis kualitas pseudo-label.

## 6. Waktu dan komputasi (perkiraan, belum diukur)

- 1 kali training nnU-Net 500 epoch di A6000: sekitar 6–8,5 jam. Angka sebenarnya diukur di minggu pertama.
- Paket disarankan (S1, S2, S2+, S4 dengan 500 epoch; ditambah satu run 100% label 1000 epoch): kira-kira 25–35 jam training untuk empat run 500 epoch ditambah 13–17 jam untuk run 1000 epoch.
- Mean Teacher dan CPS menambah beberapa jam per percobaan dan sekitar 1–2 minggu menulis kode.
- Jadwal 10 minggu: data dan pilot (1–2), skenario inti (2–4), opsional (5–6), evaluasi (7–8), penulisan (9–10).

## 7. Status sekarang

- Sudah: rencana, dokumen teknis, diagram; data KiTS23 ada di komputer; kerangka folder `paper/`, `code/`, `results/`.
- Sudah juga: folder `dataset/`, split dan 86 CT berlabel (`splits/`), kode dan trainer (lulus smoke test di PC).
- Belum: persetujuan pembimbing (terakhir tercatat "menunggu"), dataset nnU-Net di server, benchmark GPU, semua percobaan.
- Naskah .docx ditunda.

## 8. Yang masih perlu diputuskan

1. Apakah pembimbing sudah setuju dengan arah ini?
2. Paket mana: minimal, disarankan, atau lengkap?
3. Mean Teacher dan CPS: skenario utama atau opsional?
4. Judul akhir, dan peran data RSUA (hanya uji eksternal awal, perlu izin etik).

Sudah diputuskan (2026-11-29): percobaan memakai KiTS23 saja. RCC-AID tidak ikut dilatih; kalau waktu cukup, dipakai sebagai **uji eksternal opsional**, yaitu model yang sudah jadi dicoba di data rumah sakit lain untuk melihat apakah hasilnya tetap bagus.
5. Tenggat TA.

## 9. Kamus kecil

- **Pseudo-label**: label tebakan model, bukan dari manusia.
- **Semi-supervised**: melatih dengan sedikit data berlabel dan banyak data tanpa label.
- **nnU-Net**: kerangka segmentasi yang mengatur sendiri pengaturan latihnya; model utama di sini.
- **KiTS23**: dataset publik CT ginjal dengan label ginjal, tumor, dan kista.
- **Patch**: potongan kecil CT 3D yang dipakai saat training.
- **Epoch**: pada nnU-Net, satu blok 250 langkah update (bukan satu putaran seluruh data).
- **Bootstrap**: mengulang pengambilan sampel acak pasien uji untuk menghitung seberapa pasti hasilnya.
- **Gap closed**: berapa persen selisih S1 ke S4 yang berhasil ditutup.

## 10. Isi folder `1NEW`

| Path | Isi |
|---|---|
| `knowledge.md`, `progress.md` | memori Claude dan daftar tugas |
| `paper/` | PDF paper dan `README.md` (paper ini untuk bagian apa) |
| `dataset/` | KiTS23 + RCC-AID dalam satu folder (`image/`, `segmentation/`) |
| `code/` | satu folder per skenario dan `common/`; `code/README.md` menjelaskan urutan kerja |
| `results/` | `results/<skenario>/<tanggal-jam>/` dengan isi file yang sama; lihat `results/README.md` |
| `../2410/new/` | dokumen dan diagram rencana (sumber) |
