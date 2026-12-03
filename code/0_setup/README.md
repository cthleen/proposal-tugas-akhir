# 0_setup — data dan pembagian (dikerjakan sekali)

Tujuan: menyiapkan semua yang dipakai bersama oleh semua skenario. Setelah folder ini selesai, split dan subset tidak boleh dibuat ulang.

Masukan: folder KiTS23 asli (`case_XXXXX/imaging.nii.gz` + `segmentation.nii.gz`), path-nya diisi di `../common/config.py` (`KITS23_DIR`); RCC-AID opsional (`RCCAID_DIR`). Keluaran: `../../dataset/` (satu folder data), `../../splits/` (daftar CT), dan dataset nnU-Net 501, 502, 506 di server (ID usulan, lihat `../common/config.py`). Dataset 503 dan 504 dibangun di `3_pseudolabel`.

## Notebook

1. `01_siapkan_data.ipynb` — isi `dataset/` (`image/`, `segmentation/`, `manifest.csv`, `case_stats.csv`). Kode: `common/data.py`.
2. `02_split_dan_dataset_nnunet.ipynb` — split 342/73/74, 86 CT berlabel (stratifikasi kista × tercile volume tumor), dataset nnU-Net, `plan_and_preprocess` dataset 502, plans disalin ke 501 dan 506, `splits_final.json`.

## Perlu dicek saat dijalankan pertama kali

- Opsi `nnUNetv2_extract_fingerprint` dan `nnUNetv2_preprocess` (`-h`); langkah 02 memakai urutan dari dokumentasi nnU-Net v2.8.1.
- `regions_class_order = [1, 3, 2]` untuk region ginjal+massa, massa, tumor (ginjal=1, lalu massa=3, lalu tumor=2 menimpa): cocokkan dengan hasil `nnUNetv2_plan_and_preprocess --verify_dataset_integrity`.
- Data val (73 CT) berlabel di semua dataset dan ikut di `imagesTr`; data test (74 CT) tidak ikut training.

## Status

- [ ] 01 · [ ] 02
