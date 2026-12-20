# Panduan Menjalankan Eksperimen di Server GPU Lokal (RTX 5090 32 GB / RTX A6000 48 GB)

Seluruh trainer inti di `code/` (cabang `local-gpu` / `new`) bekerja **100% native** di Linux + CUDA tanpa ketergantungan Google Colab atau Google Drive. Folder `code/scripts_server/` menyediakan orkestrator siap pakai khusus server GPU pribadi (RTX 5090 32 GB atau RTX A6000 48 GB).

## 1. Persiapan Lingkungan (Sekali)
```bash
git clone -b local-gpu https://github.com/cthleen/proposal-tugas-akhir.git
cd proposal-tugas-akhir
pip install nnunetv2==2.8.1 wandb nibabel scipy
wandb login   # login sekali (simpan di ~/.netrc, JANGAN simpan API key di repo)
```

Set variabel lingkungan (sesuaikan path disk lokal yang lega ≥ 180 GB):
```bash
export KITS23_DIR=/data/kits23/dataset
export DATA_ROOT=/data/kits23_nnunet
export nnUNet_raw=$DATA_ROOT/raw
export nnUNet_preprocessed=$DATA_ROOT/preprocessed
export nnUNet_results=$DATA_ROOT/results
export PREDICTIONS_DIR=$DATA_ROOT/predictions
```

## 2. Setup Data, Preprocess Anti-OOM, & Audit HU (Sekali)
```bash
bash code/scripts_server/run_0_setup_local.sh
```
Langkah ini otomatis: memasang 7 trainer kustom, membangun `dataset/` via hardlink, membuat `Dataset502` plans, mem-preprocess `Dataset501` secara resumable (aman dari OOM pada `kits23_00223`), menyiapkan `10persen` untuk 3 seed (`42`, `8760`, `432`), dan menyimpan `results/audit_norm_stats.json`.

## 3. Verifikasi GPU & Gerbang Benchmark 5 Epoch
Jalankan di dalam `tmux`:
```bash
cd code
python3 -m common.smoke_test                                         # uji end-to-end GPU (~3-5 menit)
python3 scripts_server/run_all_seeds.py --profile 5090 --seeds 42 --stage baseline --wandb
# Setelah S-10 seed 42 selesai & ST++ membangun pl_semua_10:
python3 scripts_server/run_bench_gpu.py --profile 5090 --epochs 5    # ganti --profile a6000 jika pakai A6000
```
- **Target gerbang:** `peak_vram < 32000 MB` (RTX 5090) / `< 48000 MB` (A6000) dan `steady_median_s < 140 s/epoch`.
- Jika `6_cps_10` mepet VRAM di RTX 5090 (32 GB), jalankan ulang dengan `--no-compile` (mematikan `torch.compile` untuk menghemat VRAM tanpa mengubah batch size).

## 4. Jalankan Antrean Eksperimen Penuh (3 Seed, Auto-Skip & Auto-Resume)
```bash
cd code
# Jalankan seluruh rangkaian (ref 100%, baseline S-10, offline S-PL/S-PLstab/S-PLrand, online S-BCP/S-AD-MT/S-CPS)
python3 scripts_server/run_all_seeds.py --profile 5090 --stage all --seeds 42 8760 432 --wandb

# Atau jalankan bertahap per keluarga metode:
python3 scripts_server/run_all_seeds.py --profile a6000 --stage offline --seeds 42 8760 432 --wandb
python3 scripts_server/run_all_seeds.py --profile a6000 --stage online  --seeds 42 8760 432 --wandb
```
- Semua run otomatis masuk W&B: entity `jeremymattathiasmboe-ai-research`, project `kits23-new`.
- Skenario yang sudah punya `checkpoint_final.pth` otomatis dilewati (`[SKIP]`), dan yang terputus otomatis dilanjutkan (`--resume`).
- Data uji (`test`, 74 CT) **tidak pernah disentuh** oleh skrip ini — baru dibuka sekali saat evaluasi final dengan `python3 -m common.infer all test --allow-test`.

## 5. Estimasi Waktu per Skenario (500 Epoch)
| Skenario | RTX 5090 (32 GB) | RTX A6000 (48 GB) |
|---|---:|---:|
| `S-100 (500ep)`, `S-10`, `S-PL`, `S-PLstab`, `S-PLrand` | ~3,1–3,6 jam | ~5,5–7,5 jam |
| `S-100 (1000ep)` | ~6,5–7,2 jam | ~11–14 jam |
| `S-BCP` (per seed) | ~6–8 jam | ~10–14 jam |
| `S-AD-MT` (per seed) | ~8–10 jam | ~13–18 jam |
| `S-CPS` (per seed) | ~10–14 jam | ~16–22 jam |

*(Angka RTX 5090 untuk 500 ep offline terukur; angka metode online & A6000 adalah estimasi awal yang diverifikasi lewat `run_bench_gpu.py`.)*
