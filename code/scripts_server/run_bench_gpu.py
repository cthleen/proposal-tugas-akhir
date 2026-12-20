"""Gerbang benchmark GPU lokal (RTX 5090 32 GB / RTX A6000 48 GB) selama 5-10 epoch
untuk seluruh trainer online SSL (S-AD-MT, S-BCP, S-CPS) di direktori temp terisolasi.

Jalankan dari folder code/:
    python3 scripts_server/run_bench_gpu.py --profile 5090 --epochs 5
    python3 scripts_server/run_bench_gpu.py --profile a6000 --epochs 5
"""
import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

PROFILE_LIMITS_MB = {
    "5090": 32000,
    "a6000": 48000,
}

FOLD0_MAP = {
    "5_admt_10": "Dataset508_KiTS23_pl_semua_10/nnUNetTrainerADMT__nnUNetPlans__3d_fullres/fold_0",
    "4_bcp_10": "Dataset508_KiTS23_pl_semua_10/nnUNetTrainerBCP__nnUNetPlans__3d_fullres/fold_0",
    "6_cps_10": "Dataset508_KiTS23_pl_semua_10/nnUNetTrainerCPS__nnUNetPlans__3d_fullres/fold_0",
}


def query_vram_mb() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        return max(int(x.strip()) for x in out.splitlines() if x.strip())
    except Exception:
        return 0


def gpu_info() -> str:
    try:
        return subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
            text=True,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description="Benchmark 5-10 epoch SSL online di GPU lokal (5090 / A6000)")
    ap.add_argument("--profile", choices=["5090", "a6000"], default="5090")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--scenarios", nargs="+", default=["5_admt_10", "4_bcp_10", "6_cps_10"], choices=list(FOLD0_MAP))
    ap.add_argument("--pretrain-ckpt", default=None, help="Path checkpoint S-10 untuk 4_bcp_10 (default otomatis dari nnUNet_results)")
    ap.add_argument("--no-compile", action="store_true", help="Matikan torch.compile (fallback hemat VRAM)")
    ap.add_argument("--out", default=None, help="Simpan hasil JSON (default: results/benchmark_<profile>_<epochs>ep.json)")
    a = ap.parse_args()

    for v in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        if not os.environ.get(v):
            raise SystemExit(f"Env {v} belum diset.")

    s10_ckpt = a.pretrain_ckpt or str(
        Path(os.environ["nnUNet_results"])
        / "Dataset507_KiTS23_10persen"
        / "nnUNetTrainer_500epochs_STPP__nnUNetPlans__3d_fullres"
        / "fold_0"
        / "checkpoint_final.pth"
    )
    vram_limit = PROFILE_LIMITS_MB[a.profile]
    code_dir = Path(__file__).resolve().parents[1]
    out_path = Path(a.out) if a.out else (config.RESULTS / f"benchmark_{a.profile}_{a.epochs}ep.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "profile": a.profile,
        "gpu": gpu_info(),
        "vram_limit_mb": vram_limit,
        "epochs": a.epochs,
        "torch_compile": not a.no_compile,
        "scenarios": {},
    }

    with tempfile.TemporaryDirectory(prefix="bench_gpu_") as tmp_dir:
        tmp_res = Path(tmp_dir)
        for sc in a.scenarios:
            print(f"\n=== BENCHMARK {sc} ({a.epochs} ep, profile={a.profile}) ===", flush=True)
            env = os.environ.copy()
            env.update({
                "nnUNet_results": str(tmp_res),
                "SSL_TRAINER_EPOCHS": str(a.epochs),
                "SSL_TRAINER_ITERS": "250",
                "SSL_TRAINER_VAL_ITERS": "50",
                "WANDB_MODE": "disabled",
                "nnUNet_compile": "false" if a.no_compile else "true",
            })
            cmd = [sys.executable, "-m", "common.train", sc, "--overwrite"]
            if sc == "4_bcp_10":
                if not Path(s10_ckpt).is_file():
                    raise SystemExit(f"BCP butuh checkpoint S-10 di {s10_ckpt}. Latih 2_10persen dulu atau isi --pretrain-ckpt.")
                cmd += ["--pretrain-ckpt", s10_ckpt]

            peak = {"mb": 0}
            stop_ev = threading.Event()

            def monitor():
                while not stop_ev.is_set():
                    mb = query_vram_mb()
                    if mb > peak["mb"]:
                        peak["mb"] = mb
                    stop_ev.wait(1.0)

            t_mon = threading.Thread(target=monitor, daemon=True)
            t_mon.start()
            t0 = time.time()
            rc = subprocess.run(cmd, cwd=code_dir, env=env).returncode
            elapsed = time.time() - t0
            stop_ev.set()
            t_mon.join(timeout=3)

            fold0 = tmp_res / FOLD0_MAP[sc]
            ep_times = []
            for lf in sorted(fold0.glob("training_log_*.txt")):
                txt = lf.read_text(encoding="utf-8", errors="replace")
                ep_times += [float(x) for x in re.findall(r"Epoch time:\s*([0-9.]+)\s*s", txt)]
            steady = ep_times[1:] if len(ep_times) > 1 else ep_times
            med_s = round(statistics.median(steady), 2) if steady else None
            est_500_h = round((med_s * 500) / 3600, 2) if med_s else None

            entry = {
                "returncode": rc,
                "peak_vram_mb": peak["mb"],
                "epoch_times_s": ep_times,
                "steady_median_s": med_s,
                "est_500ep_hours": est_500_h,
                "est_3seeds_hours": round(est_500_h * 3, 2) if est_500_h else None,
                "pass_vram": peak["mb"] < vram_limit,
                "pass_speed_140s": (med_s is not None and med_s < 140.0),
                "wall_time_s": round(elapsed, 1),
            }
            report["scenarios"][sc] = entry
            print(
                f"  rc={rc} | peak_vram={peak['mb']}/{vram_limit} MB | median={med_s} s/ep "
                f"| est_500ep={est_500_h} jam | pass_vram={entry['pass_vram']} | pass_140s={entry['pass_speed_140s']}",
                flush=True,
            )

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nLaporan benchmark tersimpan ke: {out_path}")


if __name__ == "__main__":
    main()
