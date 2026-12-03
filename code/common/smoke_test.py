"""Smoke test ujung-ke-ujung dengan data sintetis kecil, memakai nnU-Net sungguhan.

    python -m common.smoke_test [--keep]

Menjalankan alur yang sama dengan notebook: dataset/ → split → dataset nnU-Net → plan/preprocess → plans disalin →
latih (2_25persen, 1b_100persen_500ep) → inferensi val dan unlabeled → dataset pseudo-label (503) → latih 3a.
Semua di folder sementara (dataset/, splits/, results/ asli tidak disentuh). Lama: beberapa menit di CPU.
Butuh nnunetv2 terpasang. Menulis trainer kecil `nnUNetTrainerSmoke.py` ke paket nnunetv2 (mekanisme yang sama
dibutuhkan trainer Mean Teacher dan CPS nanti). Keluar dengan kode 0 bila semua langkah lulus.
"""
import importlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TRAINER_SRC = '''import torch
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class nnUNetTrainerSmoke(nnUNetTrainer):
    """Trainer kecil untuk smoke test: 2 epoch x 4 iterasi."""

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device("cuda")):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 2
        self.num_iterations_per_epoch = 4
        self.num_val_iterations_per_epoch = 2
'''


def step(msg):
    print(f"\n=== {msg}", flush=True)


def make_case(path, seed, label, cyst):
    """CT sintetis 64^3: badan, ginjal (1), tumor (2), kista (3 bila cyst)."""
    import nibabel as nib
    import numpy as np
    from nibabel import orientations as o
    rng = np.random.default_rng(seed)
    g = np.stack(np.meshgrid(*[np.arange(64)] * 3, indexing="ij"), -1).astype(float)

    def ball(c, r):
        return ((g - np.array(c)) ** 2).sum(-1) <= r * r

    c = rng.integers(22, 42, 3)
    kidney, tumor = ball(c, 12), ball(c + [3, 0, 0], 5)
    lab = np.zeros((64,) * 3, np.uint8)
    lab[kidney] = 1
    lab[tumor] = 2
    if cyst:
        lab[ball(c - [6, 4, 0], 3) & kidney & ~tumor] = 3
    ct = np.where(ball((32, 32, 32), 28), 40.0, -900.0) + rng.normal(0, 15, (64,) * 3)
    ct[kidney] = 110
    ct[tumor] = 60
    ct[lab == 3] = 10
    arr = lab if label else ct.astype(np.int16)
    img = nib.Nifti1Image(arr, np.diag([1.5, 1.5, 1.5, 1.0]))
    t = o.ornt_transform(o.axcodes2ornt(("R", "A", "S")), o.axcodes2ornt(("I", "P", "L")))
    nib.save(img.as_reoriented(t), str(path))


def main(keep=False):
    tmp = Path(tempfile.mkdtemp(prefix="smoke_"))
    print("folder sementara:", tmp)
    # lingkungan nnU-Net harus diisi sebelum config dibaca
    for k, v in {"nnUNet_raw": "raw", "nnUNet_preprocessed": "preprocessed", "nnUNet_results": "nnunet_results",
                 "PREDICTIONS_DIR": "predictions"}.items():
        os.environ[k] = str(tmp / v)
    import torch
    on_gpu = torch.cuda.is_available()
    os.environ["NNUNET_DEVICE"] = "cuda" if on_gpu else "cpu"
    if not on_gpu:
        os.environ["nnUNet_compile"] = "f"
    from . import config
    importlib.reload(config)
    from . import data, infer, runlog, train
    import nibabel as nib
    import nnunetv2

    config.DATASET, config.SPLITS, config.RESULTS = tmp / "dataset", tmp / "splits", tmp / "results"
    config.SPLIT, config.N_LABELED, config.SOURCES = {"train": 8, "val": 2, "test": 2}, 4, ("kits23",)
    for sc in ("1a_100persen_1000ep", "1b_100persen_500ep", "2_25persen", "3a_pseudolabel_semua"):
        config.SCENARIOS[sc]["trainer"] = "nnUNetTrainerSmoke"

    def sh(*cmd):
        print("$", " ".join(cmd), flush=True)
        r = subprocess.run(config.resolve(cmd), env=config.child_env(), capture_output=True, text=True)
        if r.returncode:
            print(r.stdout[-3000:], r.stderr[-3000:])
            raise SystemExit(f"gagal: {' '.join(cmd)}")

    def check(cond, msg):
        print(("OK   " if cond else "GAGAL ") + msg, flush=True)
        if not cond:
            raise SystemExit(f"GAGAL: {msg}")

    step("trainer dipasang ke paket nnunetv2 (smoke, Mean Teacher, CPS)")
    dst = Path(nnunetv2.__path__[0]) / "training" / "nnUNetTrainer" / "nnUNetTrainerSmoke.py"
    dst.write_text(TRAINER_SRC, encoding="utf-8")
    from . import install_trainers
    print(dst, "|", install_trainers.install())
    check(install_trainers.stale() == [], "trainer SSL terpasang sama dengan code/")
    os.environ.update({"SSL_TRAINER_EPOCHS": "2", "SSL_TRAINER_ITERS": "3", "SSL_TRAINER_VAL_ITERS": "2",
                       "nnUNet_n_proc_DA": "2"})

    step("data sintetis -> dataset/")
    kits = tmp / "kits23" / "dataset"   # bentuk asli KiTS23: case_XXXXX/{imaging,segmentation}.nii.gz
    rcc = tmp / "RCC-AID"
    for d in ("images", "annotations"):
        (rcc / d).mkdir(parents=True)
    for i in range(12):
        (kits / f"case_{i:05d}").mkdir(parents=True)
        make_case(kits / f"case_{i:05d}" / "imaging.nii.gz", i, False, i % 2)
        make_case(kits / f"case_{i:05d}" / "segmentation.nii.gz", i, True, i % 2)
    for i in range(2):
        make_case(rcc / "images" / f"KICH_{i}.nii.gz", 50 + i, False, 1)
        make_case(rcc / "annotations" / f"KICH_{i}_seg.nii.gz", 50 + i, True, 1)
    rows = data.build_dataset_folder(kits, config.DATASET, log=lambda *_: None, rcc_dir=rcc)
    data.compute_case_stats(config.DATASET, log=lambda *_: None)
    check(len(rows) == 14, "dataset/ berisi 14 CT")

    step("split dan subset berlabel")
    summ = data.write_splits()
    split, lab = data.load_splits()
    check(summ["train"][0] == 8 and len(lab["labeled"]) == 4 and len(lab["unlabeled"]) == 4, f"split 8/2/2, berlabel 4/4: {summ}")

    step("dataset nnU-Net 502, 501, 506 + plan dan preprocess")
    folds = {k: data.build_nnunet_dataset(k, data.members(k, split, lab)) for k in ("25persen", "100persen", "ssl")}
    data.build_pred_inputs(split, lab)
    src = str(config.DATASETS["25persen"][0])
    sh("nnUNetv2_plan_and_preprocess", "-d", src, "-c", config.NNUNET_CONFIG, "--verify_dataset_integrity")
    for key in ("100persen", "ssl"):
        did = str(config.DATASETS[key][0])
        sh("nnUNetv2_extract_fingerprint", "-d", did)
        data.copy_dataset_json(key)
        sh("nnUNetv2_move_plans_between_datasets", "-s", src, "-t", did, "-sp", config.PLANS, "-tp", config.PLANS)
        sh("nnUNetv2_preprocess", "-d", did, "-plans_name", config.PLANS, "-c", config.NNUNET_CONFIG)
    for key in folds:
        data.write_splits_final(key, folds[key])
    plans = {k: json.loads((Path(os.environ["nnUNet_preprocessed"]) / train.dataset_name(k) / f"{config.PLANS}.json").read_text())
             for k in ("25persen", "100persen")}
    check(plans["25persen"]["configurations"]["3d_fullres"]["patch_size"] == plans["100persen"]["configurations"]["3d_fullres"]["patch_size"],
          "plans 100persen = plans 25persen (patch_size sama)")

    def run_ok(scenario):
        step(f"latih {scenario}")
        check(train.check_ready(scenario) == [], f"{scenario}: prasyarat lengkap")
        check(train.run(scenario) == 0, f"{scenario}: nnUNetv2_train selesai")
        run = runlog.latest_run(scenario)
        files = {p.name for p in run.iterdir()}
        check({"run.json", "config.json", "stdout.log", "train_log.txt", "progress.png", "nnunet_val_summary.json"} <= files,
              f"{scenario}: berkas run lengkap {sorted(files)}")
        info = json.loads((run / "run.json").read_text())
        check(info["status"] == "done" and info["returncode"] == 0, f"{scenario}: run.json status done")
        return run

    run25 = run_ok("2_25persen")
    n_runs = len(list((config.RESULTS / "2_25persen").iterdir()))
    check(train.run("2_25persen") == 3 and len(list((config.RESULTS / "2_25persen").iterdir())) == n_runs,
          "latih ulang tanpa --overwrite ditolak (model lama aman, tidak ada folder run baru)")
    run_ok("1b_100persen_500ep")

    step("inferensi val, unlabeled, dan semua skenario")
    check(infer.run("2_25persen", "val") == 0, "infer val")
    check(infer.run("2_25persen", "unlabeled") == 0, "infer unlabeled (TTA mati + probabilitas)")
    pred = Path(os.environ["PREDICTIONS_DIR"]) / "2_25persen" / run25.name
    check(len(list((pred / "val").glob("*.nii.gz"))) == 2, "prediksi val: 2 CT")
    check(len(list((pred / "unlabeled").glob("*.nii.gz"))) == 4 and len(list((pred / "unlabeled").glob("*.npz"))) == 4,
          "prediksi unlabeled: 4 CT + 4 file probabilitas")
    try:
        infer.run("2_25persen", "test")
    except PermissionError:
        check(True, "test ditolak tanpa allow_test")
    else:
        check(False, "test seharusnya ditolak")
    check(infer.run("all", "val") == 0, "infer val untuk semua skenario yang punya run")
    seg = nib.load(str(next((pred / "unlabeled").glob("*.nii.gz")))).get_fdata()
    check(set(seg.astype(int).ravel()) <= {0, 1, 2, 3}, "label prediksi hanya 0-3 (region -> integer)")

    step("dataset pseudo-label 503 dari prediksi, latih 3a")
    mem = data.members("pl_semua", split, lab)
    folds["pl_semua"] = data.build_nnunet_dataset("pl_semua", mem, pred / "unlabeled")
    did = str(config.DATASETS["pl_semua"][0])
    sh("nnUNetv2_extract_fingerprint", "-d", did)
    data.copy_dataset_json("pl_semua")
    sh("nnUNetv2_move_plans_between_datasets", "-s", src, "-t", did, "-sp", config.PLANS, "-tp", config.PLANS)
    sh("nnUNetv2_preprocess", "-d", did, "-plans_name", config.PLANS, "-c", config.NNUNET_CONFIG)
    data.write_splits_final("pl_semua", folds["pl_semua"])
    run_ok("3a_pseudolabel_semua")

    step("Mean Teacher dan CPS (dataset 506)")
    for sc in ("4_meanteacher", "5_cps"):
        run = run_ok(sc)
        fd = Path(json.loads((run / "run.json").read_text())["path_fold_dir"])
        log = (run / "train_log.txt").read_text(errors="replace")
        check("SSL: 4 CT berlabel, 4 CT tanpa label, 2 CT val" in log, f"{sc}: loader berlabel + tanpa label aktif")
        check((fd / "checkpoint_final.pth").exists(), f"{sc}: checkpoint_final.pth ada")
    check((fd.parent / "fold_0" / "model_B_final.pth").exists(), "CPS: model_B_final.pth ada")
    mt_fd = Path(json.loads((runlog.latest_run("4_meanteacher") / "run.json").read_text())["path_fold_dir"])
    check((mt_fd / "student_final.pth").exists(), "Mean Teacher: student_final.pth ada (checkpoint_final = teacher)")
    check(infer.run("4_meanteacher", "val") == 0, "infer val dengan checkpoint teacher")

    step("penanda run final")
    runlog.mark_final(run25)
    check(runlog.final_run("2_25persen") == run25, "mark_final / final_run")
    print("\nSMOKE TEST LULUS")
    if keep:
        print("folder sementara dipertahankan:", tmp)
    else:
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main("--keep" in sys.argv))
