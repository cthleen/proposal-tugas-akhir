"""Pengulangan lengan 10% dengan subset label lain (config.SEEDS_10). Dijalankan dari code/, di server.

    python 3_pseudolabel/seed_10.py prepare <seed> [--np 2]    # labeled_10_s<seed>.json + dataset 10persen_s<seed> (plan dari 502)
    python -m common.train 2_10persen_s<seed> --wandb ...
    python 3_pseudolabel/pseudolabel.py predict unlabeled --scenario 2_10persen_s<seed>   # lalu: predict val, dice val,
    #   dice unlabeled, select, report (semua dengan --scenario yang sama)
    python 3_pseudolabel/seed_10.py build-pl <seed> [--np 2]   # dataset pl_yakin_10_s<seed> dari selected.json
    python -m common.train 3b_pseudolabel_yakin_10_s<seed> --wandb ...

Seed 42 tidak lewat skrip ini (run lengan 10% lama: labeled_10.json, dataset 507-509).
--np = jumlah proses nnUNetv2_preprocess (kecilkan bila OOM pada CT besar, mis. kits23_00223).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, data  # noqa: E402
import pseudolabel  # noqa: E402


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(config.resolve(list(cmd)), check=True, env=config.child_env())


def preprocess(key, folds, n_proc):
    """Seperti 0_setup/02: plans disalin dari dataset 25persen supaya arsitektur dan preprocessing identik."""
    src, did = str(config.DATASETS[config.PLANS_SOURCE][0]), str(config.DATASETS[key][0])
    sh("nnUNetv2_extract_fingerprint", "-d", did, "-np", str(n_proc))
    data.copy_dataset_json(key)
    sh("nnUNetv2_move_plans_between_datasets", "-s", src, "-t", did, "-sp", config.PLANS, "-tp", config.PLANS)
    sh("nnUNetv2_preprocess", "-d", did, "-plans_name", config.PLANS, "-c", config.NNUNET_CONFIG, "-np", str(n_proc))
    print(data.write_splits_final(key, folds))


def check_seed(seed):
    if seed not in config.SEEDS_10[1:]:
        raise SystemExit(f"seed {seed} tidak ada di config.SEEDS_10[1:] = {config.SEEDS_10[1:]}")
    return f"_s{seed}"


def prepare(seed, n_proc):
    t = check_seed(seed)
    if not (config.SPLITS / config.LABEL_FILES["10" + t]).exists():
        print(data.write_labeled_10(seed=seed))
    split, lab = data.load_splits(labels="10" + t)
    key = "10persen" + t
    folds = data.build_nnunet_dataset(key, data.members(key, split, lab))
    preprocess(key, folds, n_proc)


def build_pl(seed, n_proc):
    t = check_seed(seed)
    pseudolabel.SCENARIO = "2_10persen" + t
    sel = json.loads((pseudolabel.out_dir() / "selected.json").read_text())
    split, lab = data.load_splits(labels="10" + t)
    assert set(sel["selected"]) <= set(lab["unlabeled"]) and len(sel["selected"]) == round(len(lab["unlabeled"]) / 2)
    key = "pl_yakin_10" + t
    folds = data.build_nnunet_dataset(key, data.members(key, split, lab, selected=sel["selected"]),
                                      pseudo_dir=pseudolabel.pred_dir("unlabeled"))
    preprocess(key, folds, n_proc)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "build-pl"])
    ap.add_argument("seed", type=int)
    ap.add_argument("--np", type=int, default=2)
    a = ap.parse_args()
    {"prepare": prepare, "build-pl": build_pl}[a.cmd](a.seed, a.np)
