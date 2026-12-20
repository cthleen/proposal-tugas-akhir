#!/usr/bin/env bash
# Setup sekali di server GPU lokal (RTX 5090 32 GB / RTX A6000 48 GB) — Linux.
# Contoh pemakaian:
#   export KITS23_DIR=/data/kits23/dataset
#   export DATA_ROOT=/data/kits23_nnunet
#   bash code/scripts_server/run_0_setup_local.sh

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
CODE_DIR="${REPO_ROOT}/code"

DATA_ROOT="${DATA_ROOT:-${REPO_ROOT}/nnunet_data}"
export KITS23_DIR="${KITS23_DIR:?Isi KITS23_DIR ke folder kits23/dataset (berisi case_00000/ ...)}"
export nnUNet_raw="${nnUNet_raw:-${DATA_ROOT}/raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-${DATA_ROOT}/preprocessed}"
export nnUNet_results="${nnUNet_results:-${DATA_ROOT}/results}"
export PREDICTIONS_DIR="${PREDICTIONS_DIR:-${DATA_ROOT}/predictions}"
N_PROC="${N_PROC:-4}"

mkdir -p "${nnUNet_raw}" "${nnUNet_preprocessed}" "${nnUNet_results}" "${PREDICTIONS_DIR}"

echo "=== 1. CEK GPU & LINGKUNGAN ==="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python3 -c "import torch, nnunetv2; print('PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| nnU-Net:', nnunetv2.__version__ if hasattr(nnunetv2, '__version__') else 'installed')"

echo "=== 2. PASANG 7 TRAINER KUSTOM ==="
cd "${CODE_DIR}"
python3 -m common.install_trainers

echo "=== 3. BANGUN dataset/ (HARDLINK) & case_stats.csv ==="
python3 -m common.data build "${N_PROC}"
if [ ! -f "${REPO_ROOT}/dataset/case_stats.csv" ]; then
    python3 -m common.data stats
fi

echo "=== 4. BANGUN Dataset502 (PLANS) & Dataset501 (PREPROCESS ANTI-OOM) ==="
python3 - <<'PY'
import gc, os, shutil, subprocess, sys
from multiprocessing import get_context
from pathlib import Path
from batchgenerators.utilities.file_and_folder_operations import load_json
from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.utils import get_filenames_of_train_images_and_targets

sys.path.insert(0, os.getcwd())
from common import config, data

n_proc = int(os.environ.get("N_PROC", "4"))
split, lab = data.load_splits()
folds = {}
for key in ("25persen", "100persen"):
    folds[key] = data.build_nnunet_dataset(key, data.members(key, split, lab))
data.build_pred_inputs(split, lab)  # val saja, test tetap terkunci

def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(config.resolve(list(cmd)), check=True, env=config.child_env())

pre = Path(os.environ["nnUNet_preprocessed"])
if not (pre / "Dataset502_KiTS23_25persen" / f"{config.PLANS}.json").is_file():
    sh("nnUNetv2_extract_fingerprint", "-d", "502", "-np", str(n_proc))
    data.copy_dataset_json("25persen")
    sh("nnUNetv2_plan_experiment", "-d", "502")
    data.write_splits_final("25persen", folds["25persen"])

ds501 = "Dataset501_KiTS23_100persen"
if not (pre / ds501 / f"{config.PLANS}.json").is_file():
    sh("nnUNetv2_extract_fingerprint", "-d", "501", "-np", str(n_proc))
    data.copy_dataset_json("100persen")
    sh("nnUNetv2_move_plans_between_datasets", "-s", "502", "-t", "501", "-sp", config.PLANS, "-tp", config.PLANS)

# Resumable preprocess untuk Dataset501 (pisahkan kits23_00223 agar tidak OOM)
raw_dir = Path(os.environ["nnUNet_raw"]) / ds501
pre_dir = pre / ds501
out_dir = pre_dir / f"{config.PLANS}_{config.NNUNET_CONFIG}"
gt_dir = pre_dir / "gt_segmentations"
out_dir.mkdir(parents=True, exist_ok=True)
gt_dir.mkdir(parents=True, exist_ok=True)
plans_file = str(pre_dir / f"{config.PLANS}.json")
dataset_json = load_json(str(pre_dir / "dataset.json"))
dataset = get_filenames_of_train_images_and_targets(str(raw_dir), dataset_json)
for k, v in dataset.items():
    dst = gt_dir / f"{k}.nii.gz"
    if not dst.exists():
        shutil.copy2(v["label"], dst)

def is_done(k):
    return (out_dir / f"{k}.b2nd").is_file() and (out_dir / f"{k}_seg.b2nd").is_file() and (out_dir / f"{k}.pkl").is_file()

missing = [k for k in sorted(dataset) if not is_done(k)]
print(f"Dataset501: {len(dataset) - len(missing)}/{len(dataset)} selesai, sisa {len(missing)}")
if missing:
    plans_manager = PlansManager(load_json(plans_file))
    cfg_manager = plans_manager.get_configuration(config.NNUNET_CONFIG)
    pp = DefaultPreprocessor(verbose=False)
    for idx, k in enumerate(missing, 1):
        pp.run_case_save(str(out_dir / k), dataset[k]["images"], dataset[k]["label"], plans_manager, cfg_manager, dataset_json)
        gc.collect()
        if idx % 25 == 0 or idx == len(missing):
            print(f"  Dataset501 progress: {idx}/{len(missing)} ({k})", flush=True)

data.write_splits_final("100persen", folds["100persen"])
PY

echo "=== 5. SIAPKAN DATASET 10% UNTUK SEMUA 3 SEED (42, 8760, 432) ==="
for seed in 42 8760 432; do
    python3 3_pseudolabel/seed_10.py prepare "${seed}" --np 2
done

echo "=== 6. AUDIT KONSTANTA NORMALISASI HU ==="
python3 0_setup/audit_norm_stats.py --out "${REPO_ROOT}/results/audit_norm_stats.json"

echo "=== SETUP SERVER LOKAL SELESAI ==="
echo "Langkah berikutnya:"
echo "  1) Uji smoke test GPU : cd code && python3 -m common.smoke_test"
echo "  2) Benchmark 5 epoch  : cd code && python3 scripts_server/run_bench_gpu.py --profile 5090"
echo "  3) Jalankan eksperimen: cd code && python3 scripts_server/run_all_seeds.py --profile 5090 --wandb"
