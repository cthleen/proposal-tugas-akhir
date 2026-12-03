"""Inferensi nnU-Net untuk semua bagian data dan semua skenario.

    python -m common.infer <skenario|all> <val|test|unlabeled> [--run ID] [--tta | --no-tta] [--probs]
                           [--allow-test] [--dry-run]

Bagian data (daftar CT dari splits/, disiapkan code/0_setup lewat data.build_pred_inputs):
  val        73 CT validasi        TTA nyala (default), tanpa probabilitas
  test       74 CT uji             TTA nyala; hanya dengan --allow-test (evaluasi final)
  unlabeled  256 CT tanpa label    TTA mati, simpan probabilitas  -> pseudo-label dan skor keyakinan
Model = run terakhir yang selesai (--run untuk memilih). Hasil mentah ke PREDICTIONS_DIR/<skenario>/<run>/<bagian>;
path-nya dicatat di run.json. Uji mandiri: python -m common.infer
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import config, runlog
from .train import dataset_name  # noqa: F401  (dipakai notebook)


def predictions_root():
    if os.environ.get("PREDICTIONS_DIR"):
        return Path(os.environ["PREDICTIONS_DIR"])
    return Path(os.environ["nnUNet_results"]).parent / "predictions"


def predict_cmd(scenario, in_dir, out_dir, split, tta=None, probs=None, checkpoint="checkpoint_final.pth"):
    s = config.SCENARIOS[scenario]
    d = config.PREDICT_DEFAULTS[split]
    tta = d["tta"] if tta is None else tta
    probs = d["probs"] if probs is None else probs
    cmd = ["nnUNetv2_predict", "-i", str(in_dir), "-o", str(out_dir), "-d", str(config.DATASETS[s["dataset"]][0]),
           "-c", config.NNUNET_CONFIG, "-f", str(config.FOLD), "-tr", s["trainer"], "-p", config.PLANS,
           "-chk", checkpoint, "-device", config.DEVICE]
    if not tta:
        cmd.append("--disable_tta")
    if probs:
        cmd.append("--save_probabilities")
    return cmd


def run(scenario, split, run_id=None, tta=None, probs=None, allow_test=False, dry_run=False):
    if split == "test" and not allow_test:
        raise PermissionError("data test hanya untuk evaluasi final: tambahkan --allow-test")
    if scenario == "all":
        return max([run(sc, split, None, tta, probs, allow_test, dry_run) for sc in config.SCENARIOS
                    if dry_run or runlog.latest_run(sc)] or [0])
    folder = (config.RESULTS / scenario / run_id) if run_id else runlog.latest_run(scenario)
    if folder is None and not dry_run:
        print(f"{scenario}: belum ada run yang selesai, dilewati")
        return 1
    if run_id and folder != runlog.latest_run(scenario):
        print(f"peringatan: {run_id} bukan run terbaru; bobot di folder nnU-Net milik training terakhir {scenario}")
    run_name = folder.name if folder else "<run>"
    in_dir = Path(os.environ.get("nnUNet_raw", "<nnUNet_raw>")) / "_pred_inputs" / split
    out_dir = (predictions_root() if not dry_run else Path("<predictions>")) / scenario / run_name / split
    cmd = predict_cmd(scenario, in_dir, out_dir, split, tta, probs)
    if dry_run:
        print(" ".join(cmd))
        return 0
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = subprocess.run(config.resolve(cmd), env=config.child_env()).returncode
    runlog.add_info(folder, **{f"path_pred_{split}": str(out_dir), f"cmd_pred_{split}": " ".join(cmd),
                               f"returncode_pred_{split}": rc})
    return rc


def _demo():
    c = predict_cmd("2_25persen", "IN", "OUT", "unlabeled")
    assert "--disable_tta" in c and "--save_probabilities" in c and c[c.index("-d") + 1] == "502"
    c = predict_cmd("1b_100persen_500ep", "IN", "OUT", "val")
    assert "--disable_tta" not in c and "--save_probabilities" not in c and c[c.index("-tr") + 1] == "nnUNetTrainer_500epochs"
    assert "--disable_tta" in predict_cmd("2_25persen", "IN", "OUT", "val", tta=False)
    try:
        run("2_25persen", "test", dry_run=True)
    except PermissionError:
        pass
    else:
        raise SystemExit("test harus ditolak tanpa --allow-test")
    assert run("2_25persen", "unlabeled", dry_run=True) == 0
    assert run("all", "val", dry_run=True) == 0
    print("infer OK")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        _demo()
    else:
        ap = argparse.ArgumentParser()
        ap.add_argument("scenario", choices=["all", *config.SCENARIOS])
        ap.add_argument("split", choices=list(config.PREDICT_DEFAULTS))
        ap.add_argument("--run")
        ap.add_argument("--tta", dest="tta", action="store_true", default=None)
        ap.add_argument("--no-tta", dest="tta", action="store_false")
        ap.add_argument("--probs", action="store_true", default=None)
        ap.add_argument("--allow-test", action="store_true")
        ap.add_argument("--dry-run", action="store_true")
        a = ap.parse_args()
        sys.exit(run(a.scenario, a.split, a.run, a.tta, a.probs, a.allow_test, a.dry_run))
