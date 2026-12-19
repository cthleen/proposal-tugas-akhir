"""Pengulangan lengan 10% pada 3 subset label (config.SEEDS_10 = 42, 8760, 432). Dijalankan dari code/, di server.

    python 3_pseudolabel/seed_10.py verify-reuse 509                # SEKALI, sebelum dipakai: reuse vs nnUNetv2_preprocess asli
    python 3_pseudolabel/seed_10.py prepare <seed> [--np 2]         # labeled_10[_s<seed>].json + dataset 10persen[_s<seed>]
    python -m common.train 2_10persen[_s<seed>] --wandb ...         # latih S-10 baru (simpan 3 checkpoint: 167, 333, 500)
    python 3_pseudolabel/stplusplus.py predict unlabeled --scenario 2_10persen[_s<seed>]
    python 3_pseudolabel/stplusplus.py score unlabeled --scenario 2_10persen[_s<seed>]
    python 3_pseudolabel/stplusplus.py select --scenario 2_10persen[_s<seed>]
    python 3_pseudolabel/seed_10.py build-stpp <seed> [--np 2]      # dataset pl_semua_10 (S-PL & SSL online), plstab_10 (S-PLstab), pl_acak_10 (S-PLrand)
    python 3_pseudolabel/seed_10.py prepare-online <seed> [--np 2]  # hanya pl_semua_10[_s<seed>] dari M_i3 S-10 baru untuk S-BCP/S-AD-MT/S-CPS
    python 3_pseudolabel/seed_10.py prepare-ssl <seed> [--np 2]     # (cadangan/ablasi fg=0.0) dataset ssl_10[_s<seed>] mask kosong
    python 3_pseudolabel/seed_10.py build-pl <seed> [--np 2]        # (lama) dataset pl_yakin_10_s<seed> dari pseudolabel.py

Preprocess TIDAK memakai nnUNetv2_preprocess, tetapi common.prep_reuse: gambar dan label asli di-hardlink dari
preprocessed Dataset501 (config.PREP_REUSE_SOURCE); hanya label pseudo-label/kosong yang dibuat ulang (tanpa resample gambar,
jadi CT besar seperti kits23_00223 tidak OOM), disertai verifikasi checksum manifest anti-cache basi.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, data, prep_reuse  # noqa: E402
import pseudolabel  # noqa: E402
import stplusplus  # noqa: E402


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


def suffix_of(seed):
    if seed not in config.SEEDS_10:
        raise SystemExit(f"seed {seed} tidak ada di config.SEEDS_10 = {config.SEEDS_10}")
    return "" if seed == config.SEED else f"_s{seed}"


def prepare(seed, n_proc):
    t = suffix_of(seed)
    if not (config.SPLITS / config.LABEL_FILES["10" + t]).exists():
        print(data.write_labeled_10(seed=seed))
    split, lab = data.load_splits(labels="10" + t)
    key = "10persen" + t
    folds = data.build_nnunet_dataset(key, data.members(key, split, lab))
    preprocess(key, folds, n_proc)


def prepare_online(seed, n_proc):
    """Bangun pl_semua_10[_s<seed>] (34 GT + 308 mask M_i3 dari S-10 baru) untuk panduan class_locations SSL online
    (S-BCP, S-AD-MT, S-CPS) dan untuk S-PL. Target unlabeled dibuang total oleh _PairedLoader di trainer online."""
    t = suffix_of(seed)
    stplusplus.SCENARIO = "2_10persen" + t
    stplusplus.RUN_ID = None
    split, lab = data.load_splits(labels="10" + t)
    pdir = stplusplus.pred_dir("unlabeled", 3)
    missing = [c for c in lab["unlabeled"] if not (pdir / f"{c}.nii.gz").exists()]
    if missing:
        raise FileNotFoundError(
            f"Mask M_i3 S-10 baru belum lengkap di {pdir} ({len(missing)} CT hilang, contoh: {missing[:3]}). "
            f"Jalankan stplusplus.py predict unlabeled --scenario 2_10persen{t} dulu."
        )
    key = "pl_semua_10" + t
    folds = data.build_nnunet_dataset(key, data.members(key, split, lab), pseudo_dir=pdir)
    preprocess(key, folds, n_proc)


def prepare_ssl(seed, n_proc):
    """(Cadangan/ablasi fg=0.0) Bangun dataset ssl_10[_s<seed>] (34 berlabel + 308 mask kosong + 73 val)."""
    t = suffix_of(seed)
    if not (config.SPLITS / config.LABEL_FILES["10" + t]).exists():
        print(data.write_labeled_10(seed=seed))
    split, lab = data.load_splits(labels="10" + t)
    key = "ssl_10" + t
    folds = data.build_nnunet_dataset(key, data.members(key, split, lab))
    preprocess(key, folds, n_proc)


def build_stpp(seed, n_proc):
    """Bangun dataset pl_semua_10 (S-PL & SSL online), plstab_10 (top 50% S-PLstab), dan pl_acak_10 (50% acak S-PLrand)
    dari M_i3 milik S-10 baru (output stplusplus.py)."""
    t = suffix_of(seed)
    stplusplus.SCENARIO = "2_10persen" + t
    stplusplus.RUN_ID = None
    sel_stpp = json.loads((stplusplus.out_dir() / "selected_stpp.json").read_text(encoding="utf-8"))
    sel_rand = json.loads((stplusplus.out_dir() / "selected_rand.json").read_text(encoding="utf-8"))
    split, lab = data.load_splits(labels="10" + t)
    expected = round(len(lab["unlabeled"]) / 2)
    assert set(sel_stpp["selected"]) <= set(lab["unlabeled"]) and len(sel_stpp["selected"]) == expected
    assert set(sel_rand["selected"]) <= set(lab["unlabeled"]) and len(sel_rand["selected"]) == expected
    pdir = stplusplus.pred_dir("unlabeled", 3)
    for key, sel in (
        ("pl_semua_10" + t, None),
        ("plstab_10" + t, sel_stpp["selected"]),
        ("pl_acak_10" + t, sel_rand["selected"]),
    ):
        folds = data.build_nnunet_dataset(key, data.members(key, split, lab, selected=sel), pseudo_dir=pdir)
        preprocess(key, folds, n_proc)


def build_pl(seed, n_proc):
    t = suffix_of(seed)
    if not t:
        raise SystemExit("build-pl (u-score lama) hanya untuk seed tambahan (8760, 432)")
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
    ap.add_argument("cmd", choices=["prepare", "prepare-online", "prepare-ssl", "build-stpp", "build-pl", "verify-reuse"])
    ap.add_argument("arg", help="seed (42/8760/432) atau dataset lama (verify-reuse, mis. 509)")
    ap.add_argument("--np", type=int, default=2)
    a = ap.parse_args()
    if a.cmd == "verify-reuse":
        verify_reuse(a.arg, a.np)
    else:
        {
            "prepare": prepare,
            "prepare-online": prepare_online,
            "prepare-ssl": prepare_ssl,
            "build-stpp": build_stpp,
            "build-pl": build_pl,
        }[a.cmd](int(a.arg), a.np)
