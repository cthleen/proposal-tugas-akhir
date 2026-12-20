"""Orkestrator eksperimen penuh di server GPU lokal (RTX 5090 32 GB / RTX A6000 48 GB).

Menjalankan seluruh 8 skenario inti + referensi S-100 (1000ep) secara urut, idempoten (skip yang
sudah punya checkpoint_final.pth), auto --resume jika terputus, dan tidak pernah menyentuh data test.

Contoh pemakaian (dari folder code/, di dalam tmux):
    python3 scripts_server/run_all_seeds.py --profile 5090 --stage all --wandb
    python3 scripts_server/run_all_seeds.py --profile a6000 --seeds 42 --stage offline --wandb
    python3 scripts_server/run_all_seeds.py --profile 5090 --seeds 42 8760 432 --stage online --wandb
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, train as ctrain  # noqa: E402


def log(msg: str):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}", flush=True)


def sh(cmd: list[str], cwd: Path, env: dict):
    log("$ " + " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


def seed_suffix(seed: int) -> str:
    return "" if seed == config.SEED else f"_s{seed}"


def train_if_needed(sc: str, args, cwd: Path, env: dict):
    fd = ctrain.fold_dir(sc)
    if (fd / "checkpoint_final.pth").is_file():
        log(f"[SKIP] {sc}: sudah selesai ({fd / 'checkpoint_final.pth'}).")
        return
    cmd = [sys.executable, "-m", "common.train", sc]
    if (fd / "checkpoint_latest.pth").is_file():
        log(f"[RESUME] {sc}: melanjutkan dari {fd / 'checkpoint_latest.pth'}")
        cmd.append("--resume")
    else:
        log(f"[START] {sc}")
    if args.wandb:
        cmd += ["--wandb", "--wandb-project", args.wandb_project]
        if args.wandb_entity:
            cmd += ["--wandb-entity", args.wandb_entity]
    if args.dry_run:
        cmd.append("--dry-run")
    sh(cmd, cwd, env)


def infer_val_if_needed(sc: str, args, cwd: Path, env: dict):
    if args.dry_run:
        return
    sh([sys.executable, "-m", "common.infer", sc, "val"], cwd, env)


def run_seed_pipeline(seed: int, stage: str, args, cwd: Path, env: dict):
    t = seed_suffix(seed)
    s10 = f"2_10persen{t}"
    s_pl = f"3a_pseudolabel_semua_10{t}"
    s_plstab = f"3b_plstab_10{t}"
    s_plrand = f"3c_pseudolabel_acak_10{t}"
    s_bcp = f"4_bcp_10{t}"
    s_admt = f"5_admt_10{t}"
    s_cps = f"6_cps_10{t}"

    if stage in ("all", "baseline"):
        train_if_needed(s10, args, cwd, env)
        infer_val_if_needed(s10, args, cwd, env)

    if stage in ("all", "offline"):
        # Pastikan S-10 sudah punya 3 checkpoint lalu jalankan ST++ & build dataset turunan
        if not args.dry_run:
            stpp = [sys.executable, "3_pseudolabel/stplusplus.py"]
            for sub in (
                ["predict", "val", "--scenario", s10],
                ["predict", "unlabeled", "--scenario", s10],
                ["score", "val", "--scenario", s10],
                ["score", "unlabeled", "--scenario", s10],
                ["dice", "val", "--scenario", s10],
                ["dice", "unlabeled", "--scenario", s10],
                ["select", "--scenario", s10],
                ["report", "--scenario", s10],
            ):
                sh(stpp + sub, cwd, env)
            sh([sys.executable, "3_pseudolabel/seed_10.py", "build-stpp", str(seed), "--np", str(args.np)], cwd, env)
        for sc in (s_pl, s_plstab, s_plrand):
            train_if_needed(sc, args, cwd, env)
            infer_val_if_needed(sc, args, cwd, env)

    if stage in ("all", "online"):
        if not args.dry_run:
            # Pastikan pl_semua_10[_s<seed>] sudah siap sebelum training online
            sh([sys.executable, "3_pseudolabel/seed_10.py", "prepare-online", str(seed), "--np", str(args.np)], cwd, env)
        for sc in (s_bcp, s_admt, s_cps):
            train_if_needed(sc, args, cwd, env)
            infer_val_if_needed(sc, args, cwd, env)


def main():
    ap = argparse.ArgumentParser(description="Orkestrator eksperimen KiTS23 SSL di GPU lokal (5090 / A6000)")
    ap.add_argument("--profile", choices=["5090", "a6000"], default="5090",
                    help="Profil GPU lokal (5090 = 32 GB, a6000 = 48 GB)")
    ap.add_argument("--stage", choices=["all", "ref100", "baseline", "offline", "online"], default="all")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(config.SEEDS_10), choices=list(config.SEEDS_10))
    ap.add_argument("--np", type=int, default=2, help="Worker prep_reuse (default 2 agar aman RAM)")
    ap.add_argument("--no-compile", action="store_true", help="Matikan torch.compile bila butuh hemat VRAM")
    ap.add_argument("--wandb", action="store_true")
    ap.add_argument("--wandb-project", default="kits23-new")
    ap.add_argument("--wandb-entity", default="jeremymattathiasmboe-ai-research")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        if not os.environ.get(v) and not a.dry_run:
            raise SystemExit(f"Env {v} belum diset. Jalankan export nnUNet_raw/preprocessed/results dulu.")

    env = os.environ.copy()
    env["nnUNet_compile"] = "false" if a.no_compile else "true"
    # Profil 5090 (32 GB) / A6000 (48 GB): aktifkan expandable_segments untuk kurangi fragmentasi VRAM
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    code_dir = Path(__file__).resolve().parents[1]
    log(f"=== MULAI RUNNER SERVER LOKAL (profile={a.profile}, stage={a.stage}, seeds={a.seeds}) ===")

    if a.stage in ("all", "ref100"):
        for sc in ("1b_100persen_500ep", "1a_100persen_1000ep"):
            train_if_needed(sc, a, code_dir, env)
            infer_val_if_needed(sc, a, code_dir, env)

    if a.stage in ("all", "baseline", "offline", "online"):
        for seed in a.seeds:
            log(f"--- SEED {seed} ---")
            run_seed_pipeline(seed, a.stage, a, code_dir, env)

    log("=== SELURUH ANTREAN SELESAI ===")


if __name__ == "__main__":
    main()
