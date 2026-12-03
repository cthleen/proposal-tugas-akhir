# paper/ — peta bacaan

31 PDF dari sumber publik (arXiv, Research Square, Nature). Folder = kelompok topik. Nama file = PenulisPertamaTahun_Singkatan.pdf; huruf setelah nama (YangL, YangY, HuangY, ChenX, ...) membedakan penulis bermarga sama.

Jenis paper:

- **dasar** — teori atau metode yang dipakai langsung di TA.
- **penelitian sebelumnya** — kandidat baris tabel Bab II (Judul | Dataset | Metode dan performa | Gap).
- **dataset/evaluasi** — dipakai di Bab III (data, metrik).

Kolom "Isi singkat" bersumber dari judul/abstrak dan dokumen riset (`../knowledge.md`). Angka dari dokumen riset belum dicocokkan ke PDF kecuali bila `progress.md` menyebut sudah.

## Urutan baca yang disarankan

1. nnU-Net Revisited → 2. ST++ → 3. Mean Teacher dan UA-MT → 4. CPS dan 3D-CPS → 5. FLARE23 (Ma; Zhuang) → 6. KiTS21 dan juara KiTS23 → 7. Krenzer (label terbatas di KiTS23).

## 1_dasar_dan_evaluasi

| File | Isi singkat | Jenis | Dipakai untuk |
|---|---|---|---|
| `Ronneberger2015_U-Net.pdf` | arsitektur U-Net (encoder–decoder dengan skip connection) | dasar | Bab II dasar teori |
| `Cicek2016_3D-U-Net.pdf` | U-Net 3D untuk segmentasi volumetrik | dasar | Bab II dasar teori |
| `Milletari2016_V-Net.pdf` | V-Net; Dice loss untuk segmentasi volumetrik | dasar | Bab II dan III (loss Dice + CE) |
| `Isensee2018_nnU-Net.pdf` | nnU-Net, versi arXiv awal (versi jurnal Nature Methods 2021 berbayar) | dasar | Bab II; Bab III (model) |
| `Isensee2024_nnU-Net-Revisited.pdf` | audit benchmark segmentasi 3D; baseline nnU-Net/ResEnc; waktu training di KiTS | dasar, penelitian sebelumnya | Bab II; Bab III (anggaran komputasi, `knowledge.md` §3.10) |
| `MaierHein2024_Metrics-Reloaded.pdf` | panduan memilih metrik validasi | dataset/evaluasi | Bab III evaluasi |
| `Nikolov2018_Surface-Dice.pdf` | memperkenalkan Surface Dice (NSD) | dataset/evaluasi | Bab II dasar teori NSD |

Tidak terunduh: lampiran (suppl.) nnU-Net Revisited yang memuat tabel runtime — halaman MICCAI hanya mengembalikan HTML: https://papers.miccai.org/miccai-2024/supp/2847_supp.pdf

## 2_kits23

| File | Isi singkat | Jenis | Dipakai untuk |
|---|---|---|---|
| `Heller2023_KiTS21-Challenge.pdf` | tantangan KiTS21: data, anotasi, metrik (kelas hierarkis); KiTS23 melanjutkan formatnya | dataset/evaluasi | Bab III data dan metrik |
| `Myronenko2023_KiTS23-juara.pdf` | juara KiTS23 (ensemble MONAI Auto3DSeg) | penelitian sebelumnya | Bab II; pembanding skor |
| `Uhm2023_KiTS23-3D-U-Net-config.pdf` | peserta KiTS23 berbasis 3D U-Net; memuat tabel peringkat (menurut dokumen riset) | penelitian sebelumnya | Bab II; pembanding skor |
| `Stoica2023_KiTS23-domain-shift.pdf` | analisis data tambahan dan domain shift di KiTS23; dikutip untuk Dice kista | penelitian sebelumnya | Bab II; metrik kista |
| `ChenC2023_KiTS23-ensemble-2.5D.pdf` | ensemble 2.5D ResUNet untuk ginjal dan massa; dikutip untuk skor kista test | penelitian sebelumnya | Bab II; metrik kista |
| `AlonsoMonsalve2025_KiTS23-submanifold-sparse-conv.pdf` | sparse convolution untuk ginjal dan tumor; dikutip dokumen riset sebagai sumber skor nnU-Net 5-fold di KiTS23 | penelitian sebelumnya | Bab II; angka pembanding (perlu dicek) |
| `Krenzer2025_KiTS23-RBK-preprint.pdf` | preprint: Random Block Reconstruction (self-supervised) untuk tumor ginjal; hasil KiTS23 dengan 10% label | penelitian sebelumnya (paling dekat: label terbatas di KiTS23) | Bab II; pembanding 10% label |

## 3_pseudolabel

| File | Isi singkat | Jenis | Dipakai untuk |
|---|---|---|---|
| `Arazo2020_Pseudo-labeling-confirmation-bias.pdf` | pseudo-label dan confirmation bias | dasar | Bab II; alasan seleksi pseudo-label |
| `Xie2020_Noisy-Student.pdf` | self-training dengan student ber-noise | dasar | Bab II; S2 |
| `Sohn2020_FixMatch.pdf` | pseudo-label dengan ambang keyakinan + konsistensi | dasar | Bab II; S2+ |
| `YangL2022_ST-plus-plus.pdf` | ST++: seleksi pseudo-label per gambar | dasar | Bab III S2+ (`3b_pseudolabel_yakin`) |
| `MaJ2024_FLARE23-challenge.pdf` | ringkasan tantangan FLARE23 (organ dan tumor di CT perut) | penelitian sebelumnya | Bab II |
| `Zhuang2023_FLARE23-iterative-SSL.pdf` | iterative semi-supervised untuk organ dan tumor perut | penelitian sebelumnya | Bab II; S2 |
| `YangY2025_nnFilterMatch.pdf` | filter pseudo-label berbasis ketidakpastian di nnU-Net (preprint; dokumen riset mencatat ada inkonsistensi) | penelitian sebelumnya (pendukung) | Bab II |
| `Jin2025_IPA-CP.pdf` | pseudo-label iteratif + copy-paste untuk tumor; memuat angka Mean Teacher/CPS di LiTS 10% label | penelitian sebelumnya | Bab II; ekspektasi hasil |

Tidak terunduh: pemenang FLARE22, Huang dkk., *Revisiting nnU-Net for Iterative Pseudo Labeling and Efficient Sliding Window Inference* (OpenReview menolak unduhan otomatis, 403). Dasar S2 dan seleksi per CT; unduh manual: https://openreview.net/pdf?id=FNMbe2vLvev — simpan sebagai `HuangZ2022_FLARE22-juara-iterative-pseudo-label.pdf`.

## 4_meanteacher_cps

| File | Isi singkat | Jenis | Dipakai untuk |
|---|---|---|---|
| `Tarvainen2017_Mean-Teacher.pdf` | Mean Teacher asli | dasar | Bab II; `4_meanteacher` |
| `Yu2019_UA-MT.pdf` | Mean Teacher untuk segmentasi 3D medis + ketidakpastian (MRI atrium kiri) | dasar, penelitian sebelumnya | Bab II; `4_meanteacher` |
| `ChenX2021_CPS.pdf` | Cross Pseudo Supervision | dasar | Bab II; `5_cps` |
| `HuangY2022_3D-CPS.pdf` | 3D-CPS: CPS pada nnU-Net untuk organ perut (FLARE22); rujukan λ yang Cathleen sebut | penelitian sebelumnya | `5_cps`; cek nilai λ |
| `Bai2023_BCP.pdf` | copy-paste dua arah untuk semi-supervised medis (berbasis Mean Teacher) | penelitian sebelumnya | Bab II |
| `npjDigMed2025_SemiSup-tumor-hati-foundation-model.pdf` | semi-supervised segmentasi tumor hati CT dengan foundation model (npj Digital Medicine 2025). Dokumen riset mengutipnya untuk "Mean Teacher hanya marginal"; isinya belum dicek | penelitian sebelumnya | Bab II; ekspektasi hasil |

## 5_semisup_medis_3d

Semi-supervised segmentasi medis volumetrik. Dokumen riset menyebut ketiganya dievaluasi pada ginjal KiTS19 dengan kelas ginjal saja (belum dicek di PDF), sehingga menjadi dasar klaim celah "belum untuk tumor dan kista".

| File | Isi singkat | Jenis | Dipakai untuk |
|---|---|---|---|
| `WangY2020_Double-Uncertainty.pdf` | Double-Uncertainty Weighted Method | penelitian sebelumnya | Bab II (tabel, celah) |
| `Xu2021_CPCL.pdf` | Cyclic Prototype Consistency Learning | penelitian sebelumnya | Bab II (tabel, celah) |
| `WangJ2022_GBDL.pdf` | Bayesian deep learning untuk semi-supervised volumetrik | penelitian sebelumnya | Bab II (tabel, celah) |

## Tanpa PDF (berbayar)

- MTAN, Sun dkk. 2023 (Mean Teacher + AN-Net, KiTS19/KiTS21): https://doi.org/10.3233/XST-230133
- Dynamic Resolution Network, Liu & Han (KiTS23): https://link.springer.com/chapter/10.1007/978-3-031-54806-2_3
- nnU-Net, Nature Methods 2021 (versi arXiv ada di `1_dasar_dan_evaluasi/`).

## Kode rujukan (bukan paper)

SSL4MIS https://github.com/HiLab-git/SSL4MIS (Mean Teacher dan CPS 3D) · ST++ https://github.com/LiheYoung/ST-PlusPlus · UA-MT https://github.com/yulequan/UA-MT · nnU-Net https://github.com/MIC-DKFZ/nnUNet
