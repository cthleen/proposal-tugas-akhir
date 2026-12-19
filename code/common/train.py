"""Latih satu skenario dengan nnU-Net dan catat hasilnya ke results/<skenario>/<datetime>/.

    python -m common.train <skenario> [--dry-run] [--resume | --overwrite] [--wandb [--wandb-project P] [--wandb-entity E]]

--wandb menyalakan logger W&B bawaan nnU-Net 2.8.1 (env nnUNet_wandb_enabled/nnUNet_wandb_project; WANDB_MODE=offline
dihormati). Data run W&B disimpan di folder fold nnU-Net, jadi --resume melanjutkan run W&B yang sama.

Untuk skenario BCP (`4_bcp_10*`), checkpoint pretrain `S-10` (`2_10persen*`) pada seed yang sama WAJIB saat training
baru: otomatis dicari di `fold_dir(2_10persen*)/checkpoint_final.pth` bila `--pretrain-ckpt` & `SSL_PRETRAIN_CKPT`
tidak diisi, dan fail-fast bila belum tersedia.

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
    """Jumlah epoch dari nama trainer bawaan atau kustom nnU-Net."""
    if trainer == "nnUNetTrainer":
        return 1000
    if trainer == config.TRAINER_500_STPP:
        return int(os.environ.get("STPP_TRAINER_EPOCHS", 500))
    if trainer == config.TRAINER_500_PLBAL:
        return int(os.environ.get("PLBAL_TRAINER_EPOCHS", 500))
    if trainer in config.SSL_TRAINERS:
        return int(os.environ.get("SSL_TRAINER_EPOCHS", 500))  # bawaan trainer SSL
    m = re.fullmatch(r"nnUNetTrainer_(\d+)epochs", trainer)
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


def default_pretrain_ckpt(scenario):
    """Path default checkpoint_final.pth milik S-10 pada seed yang sama untuk skenario BCP."""
    s = config.SCENARIOS[scenario]
    src_sc = s.get("pretrain_from")
    if not src_sc or not os.environ.get("nnUNet_results"):
        return None
    return fold_dir(src_sc) / "checkpoint_final.pth"


def resolve_pretrain_ckpt(scenario, resume=False, pretrain_ckpt=None):
    """Kembalikan path checkpoint pretrain (str atau None). Untuk BCP training baru, otomatis cari S-10 seed sama."""
    s = config.SCENARIOS[scenario]
    if resume:
        return None
    if pretrain_ckpt:
        return str(pretrain_ckpt)
    env_ckpt = os.environ.get("SSL_PRETRAIN_CKPT", "").strip()
    if env_ckpt:
        return env_ckpt
    if s["trainer"] == "nnUNetTrainerBCP":
        auto = default_pretrain_ckpt(scenario)
        return str(auto) if auto is not None else None
    return None


def check_ready(scenario, resume=False, pretrain_ckpt=None):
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
    if s["trainer"] in config.CUSTOM_TRAINERS:
        from . import install_trainers
        problems += install_trainers.stale()
    if s["trainer"] in config.LABELED_JSON_TRAINERS:
        lab_file = config.labeled_file(scenario)
        if not lab_file.exists():
            problems.append(f"{lab_file} tidak ada (dibaca trainer {s['trainer']})")
    if s["trainer"] == "nnUNetTrainerBCP" and not resume:
        ckpt = resolve_pretrain_ckpt(scenario, resume=False, pretrain_ckpt=pretrain_ckpt)
        if not ckpt or not Path(ckpt).is_file():
            problems.append(
                f"BCP wajib pretrain S-10 ({s.get('pretrain_from', '2_10persen')}): "
                f"checkpoint tidak ditemukan ({ckpt}). Latih S-10 dulu atau isi --pretrain-ckpt."
            )
    return problems


def run(scenario, resume=False, dry_run=False, overwrite=False, wandb_project=None, wandb_entity=None,
        pretrain_ckpt=None):
    cmd = train_cmd(scenario, resume)
    s = config.SCENARIOS[scenario]
    ckpt = resolve_pretrain_ckpt(scenario, resume=resume, pretrain_ckpt=pretrain_ckpt)
    if dry_run:
        print(" ".join(cmd))
        if s["trainer"] in config.LABELED_JSON_TRAINERS:
            print(f"SSL_LABELED_JSON={config.labeled_file(scenario)}")
        if ckpt:
            print(f"SSL_PRETRAIN_CKPT={ckpt}")
        if wandb_project:
            print(f"W&B: project={wandb_project} entity={wandb_entity or '(default)'} mode={os.environ.get('WANDB_MODE', 'online')}")
        return 0
    problems = check_ready(scenario, resume=resume, pretrain_ckpt=pretrain_ckpt)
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
    cfg = {"scenario": scenario, "s_code": s["s"], "dataset": dataset_name(s["dataset"]), "trainer": s["trainer"],
           "epochs": epochs_of(s["trainer"]), "plans": config.PLANS, "configuration": config.NNUNET_CONFIG,
           "fold": config.FOLD, "seed_split": config.SEED, "seed_labels": s.get("seed", config.SEED),
           "labeled_json": config.labeled_file(scenario).name if "labels" in s else None,
           "pretrain_ckpt": str(ckpt) if ckpt else None,
           "nnunetv2_pinned": config.NNUNET_VERSION, "resume": resume,
           "command": " ".join(cmd), "wandb_project": wandb_project, "wandb_entity": wandb_entity,
           "split_sha256": {f: data.sha256(config.SPLITS / f) for f in ("split.json", *config.LABEL_FILES.values())
                            if (config.SPLITS / f).exists()}}
    out = runlog.new_run(scenario, cfg)
    env = config.child_env(scenario)
    if ckpt:
        env["SSL_PRETRAIN_CKPT"] = str(ckpt)
    elif resume:
        env.pop("SSL_PRETRAIN_CKPT", None)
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
    assert epochs_of("nnUNetTrainer_500epochs_STPP") == 500
    assert epochs_of("nnUNetTrainer_500epochs_PLBalanced") == 500
    for tr in config.SSL_TRAINERS:
        assert epochs_of(tr) == 500, tr
    assert epochs_of("lain") is None
    c = train_cmd("1a_100persen_1000ep")
    assert c[:5] == ["nnUNetv2_train", "501", "3d_fullres", "0", "-tr"] and c[5] == "nnUNetTrainer"
    assert train_cmd("1b_100persen_500ep")[5] == "nnUNetTrainer_500epochs"
    c = train_cmd("2_25persen", resume=True)
    assert c[1] == "502" and c[5] == "nnUNetTrainer_500epochs" and c[-1] == "--c"
    assert train_cmd("2_10persen")[5] == "nnUNetTrainer_500epochs_STPP"
    # Offline lengan 10% memakai PLBalanced & S-PLstab
    for sc in ("3a_pseudolabel_semua_10", "3b_plstab_10", "3c_pseudolabel_acak_10",
               "3a_pseudolabel_semua_10_s8760", "3b_plstab_10_s8760", "3c_pseudolabel_acak_10_s432"):
        assert train_cmd(sc)[5] == "nnUNetTrainer_500epochs_PLBalanced", sc
    assert config.SCENARIOS["3b_plstab_10"]["s"] == "S-PLstab"
    # Online SSL lengan 10% mengarah ke pl_semua_10*
    assert train_cmd("4_bcp_10")[1] == "508"
    assert train_cmd("5_admt_10")[1] == "508"
    assert train_cmd("6_cps_10")[1] == "508"
    assert train_cmd("4_bcp_10_s8760")[1] == "520"
    assert train_cmd("5_admt_10_s432")[1] == "524"
    assert config.labeled_file("4_bcp_10").name == "labeled_10.json"
    assert config.labeled_file("4_bcp_10_s8760").name == "labeled_10_s8760.json"
    assert config.labeled_file("5_admt_10_s432").name == "labeled_10_s432.json"
    assert config.labeled_file("3b_plstab_10_s8760").name == "labeled_10_s8760.json"
    assert config.labeled_file("4_meanteacher").name == "labeled_25.json"
    assert Path(config.child_env("6_cps_10_s8760")["SSL_LABELED_JSON"]).name == "labeled_10_s8760.json"
    for sc in config.SCENARIOS:
        train_cmd(sc)
    os.environ["nnUNet_results"] = "/srv/results"
    assert fold_dir("2_25persen") == Path("/srv/results/Dataset502_KiTS23_25persen/nnUNetTrainer_500epochs__nnUNetPlans__3d_fullres/fold_0")
    assert default_pretrain_ckpt("4_bcp_10") == fold_dir("2_10persen") / "checkpoint_final.pth"
    assert default_pretrain_ckpt("4_bcp_10_s8760") == fold_dir("2_10persen_s8760") / "checkpoint_final.pth"
    assert default_pretrain_ckpt("4_bcp_10_s432") == fold_dir("2_10persen_s432") / "checkpoint_final.pth"
    assert resolve_pretrain_ckpt("4_bcp_10", resume=True) is None
    assert run("2_25persen", dry_run=True) == 0
    assert run("3b_plstab_10_s8760", dry_run=True) == 0
    assert run("4_bcp_10_s8760", dry_run=True) == 0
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
        ap.add_argument("--pretrain-ckpt", default=None, help="opsional: checkpoint S-10 untuk inisialisasi BCP (default otomatis dari S-10 seed sama)")
        ap.add_argument("--wandb", action="store_true", help="log ke W&B (logger bawaan nnU-Net)")
        ap.add_argument("--wandb-project", default="kits23-ssl")
        ap.add_argument("--wandb-entity", default=None)
        a = ap.parse_args()
        sys.exit(run(a.scenario, a.resume, a.dry_run, a.overwrite,
                     a.wandb_project if a.wandb else None, a.wandb_entity, a.pretrain_ckpt))
