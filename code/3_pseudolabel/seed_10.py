"""Pengulangan lengan 10% dengan subset label lain (config.SEEDS_10). Dijalankan dari code/, di server.

    python 3_pseudolabel/seed_10.py verify-reuse 509             # SEKALI, sebelum dipakai: reuse vs nnUNetv2_preprocess asli
    python 3_pseudolabel/seed_10.py prepare <seed> [--np 2]      # labeled_10_s<seed>.json + dataset 10persen_s<seed>
    python -m common.train 2_10persen_s<seed> --wandb ...
    python 3_pseudolabel/pseudolabel.py predict unlabeled --scenario 2_10persen_s<seed>   # lalu: predict val, dice val,
    #   dice unlabeled, select, report (semua dengan --scenario yang sama)
    python 3_pseudolabel/seed_10.py build-pl <seed> [--np 2]     # dataset pl_yakin_10_s<seed> dari selected.json
    python -m common.train 3b_pseudolabel_yakin_10_s<seed> --wandb ...

Preprocess TIDAK memakai nnUNetv2_preprocess, tetapi common.prep_reuse: gambar dan label asli di-hardlink dari
preprocessed Dataset501 (config.PREP_REUSE_SOURCE); hanya label pseudo-label yang dibuat ulang (tanpa resample gambar,
jadi CT besar seperti kits23_00223 tidak OOM). Kebutuhan disk sekitar 0,2 GB per seed (label pseudo-label ±0,2 MB per CT
+ gt_segmentations berupa hardlink). Syarat: preprocessed 501 lengkap; extract_fingerprint, plans (dari 502), dan
splits_final.json tetap dibuat seperti biasa. Seed 42 tidak lewat skrip ini (lengan 10% lama: labeled_10.json, 507-509).
--np = jumlah proses (extract_fingerprint dan reuse).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, data, prep_reuse  # noqa: E402
import pseudolabel  # noqa: E402


def sh(*cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(config.resolve(list(cmd)), check=True, env=config.child_env())


def ds_name(key):
    did, name = config.DATASETS[key]
    return f"Dataset{did:03d}_{name}"


def preprocess(key, folds, n_proc):
    """Fingerprint dan plans (disalin dari 502) seperti 0_setup/02; data preprocessed dari Dataset501 (prep_reuse)."""
    src, did = str(config.DATASETS[config.PLANS_SOURCE][0]), str(config.DATASETS[key][0])
    sh("nnUNetv2_extract_fingerprint", "-d", did, "-np", str(n_proc))
    data.copy_dataset_json(key)
    sh("nnUNetv2_move_plans_between_datasets", "-s", src, "-t", did, "-sp", config.PLANS, "-tp", config.PLANS)
    prep_reuse.preprocess(ds_name(config.PREP_REUSE_SOURCE), ds_name(key), n_proc=n_proc)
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


def verify_reuse(dataset, n_proc):
    """dataset = kunci config.DATASETS atau ID (mis. 509): dataset lama yang dibuat nnUNetv2_preprocess asli."""
    key = next((k for k, (did, _) in config.DATASETS.items() if str(did) == dataset), dataset)
    ok, _ = prep_reuse.verify(ds_name(config.PREP_REUSE_SOURCE), ds_name(key), n_proc=n_proc)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prepare", "build-pl", "verify-reuse"])
    ap.add_argument("arg", help="seed (prepare, build-pl) atau dataset lama (verify-reuse, mis. 509)")
    ap.add_argument("--np", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "verify-reuse":
        verify_reuse(a.arg, a.np)
    else:
        {"prepare": prepare, "build-pl": build_pl}[a.cmd](int(a.arg), a.np)
