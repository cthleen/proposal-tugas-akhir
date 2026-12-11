"""Latih satu skenario dengan nnU-Net dan catat hasilnya ke results/<skenario>/<datetime>/.

    python -m common.train <skenario> [--dry-run] [--resume | --overwrite] [--wandb [--wandb-project P] [--wandb-entity E]]

--wandb menyalakan logger W&B bawaan nnU-Net 2.8.1 (env nnUNet_wandb_enabled/nnUNet_wandb_project; WANDB_MODE=offline
dihormati). Data run W&B disimpan di folder fold nnU-Net, jadi --resume melanjutkan run W&B yang sama.

Syarat (server): variabel lingkungan nnUNet_raw, nnUNet_preprocessed, nnUNet_results; dataset sudah
diplan/dipreprocess dengan splits_final.json (code/0_setup). Uji mandiri: python -m common.train
"""
import argparse
import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import config, data, runlog


def epochs_of(trainer):
    """Jumlah epoch dari nama trainer bawaan nnU-Net; None untuk trainer kustom."""
    if trainer == "nnUNetTrainer":
        return 1000
    m = re.fullmatch(r"nnUNetTrainer_(\d+)epochs", trainer)
    if trainer in config.SSL_TRAINERS:
        return int(os.environ.get("SSL_TRAINER_EPOCHS", 500))  # bawaan trainer SSL
    return int(m.group(1)) if m else None


def dataset_name(key):
    did, name = config.DATASETS[key]
    return f"Dataset{did:03d}_{name}"


def train_cmd(scenario, resume=False):
    s = config.SCENARIOS[scenario]
    cmd = ["nnUNetv2_train", str(config.DATASETS[s["dataset"]][0]), config.NNUNET_CONFIG, str(config.FOLD),
           "-tr", s["trainer"], "-p", config.PLANS, "-device", config.DEVICE]
    return cmd + ["--c"] if resume else cmd


def fold_dir(scenario):
    s = config.SCENARIOS[scenario]
    model = f"{s['trainer']}__{config.PLANS}__{config.NNUNET_CONFIG}"
    return Path(os.environ["nnUNet_results"]) / dataset_name(s["dataset"]) / model / f"fold_{config.FOLD}"


def check_ready(scenario):
    """Daftar masalah yang menghalangi training (kosong = siap)."""
    problems = [f"variabel lingkungan {v} belum diisi" for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results")
                if not os.environ.get(v)]
    if problems:
        return problems
    s = config.SCENARIOS[scenario]
    pre = Path(os.environ["nnUNet_preprocessed"]) / dataset_name(s["dataset"])
    for f in (f"{config.PLANS}.json", "splits_final.json", f"{config.PLANS}_{config.NNUNET_CONFIG}"):
        if not (pre / f).exists():
            problems.append(f"{pre / f} tidak ada (jalankan code/0_setup dulu)")
    if s["trainer"] in config.SSL_TRAINERS:
        from . import install_trainers
        problems += install_trainers.stale()
        if not (config.SPLITS / "labeled_25.json").exists():
            problems.append(f"{config.SPLITS / 'labeled_25.json'} tidak ada (dibaca trainer SSL)")
    return problems


def run(scenario, resume=False, dry_run=False, overwrite=False, wandb_project=None, wandb_entity=None):
    cmd = train_cmd(scenario, resume)
    if dry_run:
        print(" ".join(cmd))
        if wandb_project:
            print(f"W&B: project={wandb_project} entity={wandb_entity or '(default)'} mode={os.environ.get('WANDB_MODE', 'online')}")
        return 0
    problems = check_ready(scenario)
    if problems:
        print("\n".join(problems))
        return 2
    fd = fold_dir(scenario)
    if not resume and not overwrite and any((fd / f).exists() for f in ("checkpoint_final.pth", "checkpoint_latest.pth")):
        # nnU-Net tanpa --c mulai dari nol dan menimpa checkpoint: jangan sampai model berjam-jam hilang tanpa sengaja
        print(f"{fd} sudah berisi model. Pakai --resume untuk melanjutkan, atau --overwrite untuk melatih ulang dari nol.")
        return 3
    try:
        version = importlib.metadata.version("nnunetv2")
    except importlib.metadata.PackageNotFoundError:
        version = None
    if version != config.NNUNET_VERSION:
        print(f"peringatan: nnunetv2 terpasang {version}, rencana memakai {config.NNUNET_VERSION}")
    s = config.SCENARIOS[scenario]
    cfg = {"scenario": scenario, "s_code": s["s"], "dataset": dataset_name(s["dataset"]), "trainer": s["trainer"],
           "epochs": epochs_of(s["trainer"]), "plans": config.PLANS, "configuration": config.NNUNET_CONFIG,
           "fold": config.FOLD, "seed_split": config.SEED, "nnunetv2_pinned": config.NNUNET_VERSION, "resume": resume,
           "command": " ".join(cmd), "wandb_project": wandb_project, "wandb_entity": wandb_entity,
           "split_sha256": {f: data.sha256(config.SPLITS / f) for f in ("split.json", *config.LABEL_FILES.values())
                            if (config.SPLITS / f).exists()}}
    out = runlog.new_run(scenario, cfg)
    env = config.child_env()
    if wandb_project:
        env.update({"nnUNet_wandb_enabled": "1", "nnUNet_wandb_project": wandb_project,
                    "nnUNet_wandb_mode": os.environ.get("WANDB_MODE", "online"), "WANDB_NAME": f"{scenario}_{out.name}"})
        if wandb_entity:
            env["WANDB_ENTITY"] = wandb_entity
    try:
        with open(out / "stdout.log", "w", encoding="utf-8") as log:
            rc = subprocess.run(config.resolve(cmd), stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    except BaseException:
        runlog.finish_run(out, "aborted")
        raise
    try:
        runlog.copy_nnunet_logs(out, fd)
    except FileNotFoundError:
        pass
    if (fd / "validation" / "summary.json").exists():
        shutil.copy2(fd / "validation" / "summary.json", out / "nnunet_val_summary.json")
    runlog.finish_run(out, "done" if rc == 0 else "failed", returncode=rc, path_fold_dir=str(fd))
    print(out)
    return rc


def _demo():
    assert epochs_of("nnUNetTrainer") == 1000 and epochs_of("nnUNetTrainer_500epochs") == 500
    assert epochs_of("nnUNetTrainerMeanTeacher") == 500 and epochs_of("lain") is None
    c = train_cmd("1a_100persen_1000ep")
    assert c[:5] == ["nnUNetv2_train", "501", "3d_fullres", "0", "-tr"] and c[5] == "nnUNetTrainer"
    assert train_cmd("1b_100persen_500ep")[5] == "nnUNetTrainer_500epochs"
    c = train_cmd("2_25persen", resume=True)
    assert c[1] == "502" and c[5] == "nnUNetTrainer_500epochs" and c[-1] == "--c"
    for sc in config.SCENARIOS:
        train_cmd(sc)
    os.environ["nnUNet_results"] = "/srv/results"
    assert fold_dir("2_25persen") == Path("/srv/results/Dataset502_KiTS23_25persen/nnUNetTrainer_500epochs__nnUNetPlans__3d_fullres/fold_0")
    assert run("2_25persen", dry_run=True) == 0
    for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ.pop(v, None)
    assert len(check_ready("2_25persen")) == 3
    print("train OK")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _demo()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("scenario", choices=list(config.SCENARIOS))
        ap.add_argument("--dry-run", action="store_true")
        ap.add_argument("--resume", action="store_true")
        ap.add_argument("--overwrite", action="store_true", help="latih ulang dari nol walau model lama sudah ada")
        ap.add_argument("--wandb", action="store_true", help="log ke W&B (logger bawaan nnU-Net)")
        ap.add_argument("--wandb-project", default="kits23-ssl")
        ap.add_argument("--wandb-entity", default=None)
        a = ap.parse_args()
        sys.exit(run(a.scenario, a.resume, a.dry_run, a.overwrite,
                     a.wandb_project if a.wandb else None, a.wandb_entity))
