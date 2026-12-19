"""Smoke test ujung-ke-ujung dengan data sintetis kecil, memakai nnU-Net sungguhan.

    python -m common.smoke_test [--keep]

Menguji alur lengkap skenario inti baru lengan 10% sesuai rancangan_skenario_baru.md FINAL:
  1. Pemasangan 7 trainer kustom (`install_trainers`).
  2. Data sintetis -> split (25% & 10% nested) -> isolasi data uji di `build_pred_inputs` (default hanya `val`).
  3. Dataset 502 (plans), 501 (sumber prep_reuse), 507 (10persen) -> latih `2_10persen` (`nnUNetTrainer_500epochs_STPP`,
     3 epoch -> verifikasi checkpoint_stpp_1, checkpoint_stpp_2, checkpoint_final).
  4. `stplusplus.py` (inferensi 3 ckpt tanpa TTA & tanpa .npz, skor s_i, Dice, seleksi S-PLstab & S-PLrand, report) ->
     bangun `pl_semua_10` (508), `plstab_10` (515), `pl_acak_10` (516) memakai `prep_reuse` + uji deteksi cache basi.
  5. Uji unit logika inti: `_PairedLoader` anti-kebocoran, proyeksi bottom-up (> 0.5) 8/8 kombinasi biner,
     `weak_tf` AD-MT bebas rotasi/intensitas, `conf & ~changed` konservatif AD-MT, ramp linear & tanpa derau CPS,
     dan `compute_balanced_probabilities` 0.5/0.5 PLBalanced.
  6. Latih `3b_plstab_10` (`nnUNetTrainer_500epochs_PLBalanced`, 2 epoch -> cek rasio 0.5/0.5 & tanpa NaN).
  7. Latih `4_bcp_10` (fail-fast tanpa pretrain, auto-pretrain dari S-10, `tr_tf` seragam, resume, fail-fast sidecar `.teacher`),
     `5_admt_10` (`weak_tf` crop+mirror, resume, fail-fast sidecar `.admt`),
     `6_cps_10` (tanpa derau, tanpa 0.5, ramp linear, resume, fail-fast sidecar `.b`)
     di atas `pl_semua_10` (panduan lokasi M_i3 S-10, target U dibuang di `_PairedLoader`) + inferensi val semua skenario.

Semua berjalan di folder sementara (dataset/, splits/, results/ asli tidak disentuh).
"""
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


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


def _has_nan_loss(log_text):
    for line in log_text.splitlines():
        if ("train_loss" in line or "val_loss" in line) and re.search(r"\b(nan|inf)\b", line, re.IGNORECASE):
            return True
    return False


def _unit_checks(check):
    """Uji unit langsung kelas trainer yang terpasang di nnunetv2 untuk memastikan seluruh kontrak rancangan final."""
    import numpy as np
    import torch
    from types import SimpleNamespace
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerSSLBase import _PairedLoader, nnUNetTrainerSSLBase
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer_500epochs_PLBalanced import nnUNetTrainer_500epochs_PLBalanced
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerBCP import nnUNetTrainerBCP
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerADMT import nnUNetTrainerADMT
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerCPS import nnUNetTrainerCPS
    from nnunetv2.utilities.label_handling.label_handling import LabelManager
    from .data import DATASET_JSON

    step("uji unit kontrak trainer (anti-kebocoran, proyeksi bottom-up, weak_tf, conf_mask, CPS linear, PLBalanced)")

    # 1. _PairedLoader membuang total b["target"] + _prepare_labeled_target menolak kebocoran
    lab_batch = {"data": torch.ones(2, 1, 4, 4, 4), "target": [torch.ones(2, 3, 4, 4, 4)]}
    unl_batch = {"data": torch.zeros(2, 1, 4, 4, 4), "target": [torch.full((2, 3, 4, 4, 4), 9.0)]}
    paired = _PairedLoader(iter([lab_batch]), iter([unl_batch]))
    out = next(paired)
    check(out["data"].shape[0] == 4 and out["n_labeled"] == 2 and out["target"][0].shape[0] == 2,
          "_PairedLoader: target hanya milik batch berlabel (b['target'] dibuang total)")
    dummy_base = nnUNetTrainerSSLBase.__new__(nnUNetTrainerSSLBase)
    dummy_base.device = torch.device("cpu")
    try:
        dummy_base._prepare_labeled_target([torch.zeros(4, 3, 4, 4, 4)], nl=2)
        leaked = False
    except RuntimeError:
        leaked = True
    check(leaked, "_prepare_labeled_target: raise RuntimeError bila panjang batch target != n_labeled")

    # 2. Proyeksi hierarki bottom-up (> 0.5) identik decoder nnU-Net di seluruh 8 kombinasi biner (KM, M, T)
    lm = LabelManager(DATASET_JSON["labels"], DATASET_JSON["regions_class_order"])
    dummy_base.label_manager = lm
    dummy_base._has_kits_hierarchy = True
    combos = torch.tensor(
        [[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1]]],
        dtype=torch.float32,
    ).permute(0, 2, 1).unsqueeze(-1).unsqueeze(-1)  # (1, 3, 8, 1, 1)
    # Nilai probabilitas: 0.5 tepat harus jadi 0 (ambang > 0.5 persis decoder nnU-Net!), 0.8 jadi 1
    probs = torch.where(combos > 0.5, torch.tensor(0.8), torch.tensor(0.5))
    proj, raw, viol = dummy_base._project_hierarchy_bottom_up(probs)
    # Decoder nnU-Net resmi
    seg_nnunet = lm.convert_probabilities_to_segmentation(probs[0])
    expected_from_decoder = torch.stack([
        ((seg_nnunet == 1) | (seg_nnunet == 2) | (seg_nnunet == 3)).float(),
        ((seg_nnunet == 2) | (seg_nnunet == 3)).float(),
        (seg_nnunet == 2).float(),
    ], dim=0).unsqueeze(0)
    check(torch.equal(proj, expected_from_decoder) and viol > 0.0,
          "proyeksi bottom-up (> 0.5) identik decoder nnU-Net di semua 8/8 kombinasi biner region")

    # 3. Flag weak_unlabeled_aug hanya True pada AD-MT; weak_tf bebas SpatialTransform & intensitas
    check(nnUNetTrainerBCP.weak_unlabeled_aug is False
          and nnUNetTrainerCPS.weak_unlabeled_aug is False
          and nnUNetTrainerADMT.weak_unlabeled_aug is True,
          "weak_unlabeled_aug: True HANYA pada AD-MT, False pada BCP & CPS")
    weak_tf = nnUNetTrainerSSLBase.get_weak_transforms(
        mirror_axes=(0, 1, 2), deep_supervision_scales=[[1.0, 1.0, 1.0]],
        regions=lm.foreground_regions,
    )
    tf_names = [type(t).__name__ for t in weak_tf.transforms]
    forbidden = {"SpatialTransform", "GaussianNoiseTransform", "GaussianBlurTransform",
                 "MultiplicativeBrightnessTransform", "ContrastTransform", "GammaTransform",
                 "SimulateLowResolutionTransform"}
    check("MirrorTransform" in tf_names and not (set(tf_names) & forbidden),
          f"weak_tf AD-MT hanya MirrorTransform + seg/DS (tanpa rotasi/skala/intensitas): {tf_names}")

    # 4. AD-MT conf_mask konservatif: kanal yang berubah akibat proyeksi dinonaktifkan meski max(p, 1-p) >= 0.75
    # Contoh: KM=0.1 (sangat yakin negatif), M=0.1 (sangat yakin negatif), T=0.9 (sangat yakin positif)
    # -> raw=(0,0,1), proj=(1,1,1), changed=(1,1,0) -> conf_mask hanya 1 pada kanal T (kanal 2)!
    q_prob = torch.tensor([0.1, 0.1, 0.9], dtype=torch.float32).view(1, 3, 1, 1, 1)
    q_t, q_r, _ = dummy_base._project_hierarchy_bottom_up(q_prob)
    conf = torch.maximum(q_prob, 1.0 - q_prob) >= nnUNetTrainerADMT.conf_thresh
    changed = q_t != q_r
    cm = (conf & (~changed)).float().view(-1).tolist()
    check(cm == [0.0, 0.0, 1.0], f"AD-MT conf_mask konservatif menonaktifkan kanal berubah proyeksi: {cm}")

    # 5. CPS: tanpa atribut noise_std & ramp() LINEAR 0 -> 0.5 sampai epoch 200 lalu konstan
    check(not hasattr(nnUNetTrainerCPS, "noise_std"), "CPS: derau Gaussian independen sudah dihapus")
    dummy_cps = nnUNetTrainerCPS.__new__(nnUNetTrainerCPS)
    dummy_cps.num_epochs = 500
    dummy_cps.ramp_fraction = 0.4
    vals = []
    for ep in (0, 100, 200, 350):
        dummy_cps.current_epoch = ep
        vals.append(round(dummy_cps.cons_max * dummy_cps.ramp(), 6))
    check(vals == [0.0, 0.25, 0.5, 0.5], f"CPS ramp linear 0 -> 0.5 (epoch 0/100/200/350): {vals}")

    # 6. PLBalanced: sampling_probabilities tepat 0.5 GT / 0.5 pseudo mengikuti urutan identifiers
    ids = ["p1", "g1", "p2", "p3", "g2"]
    probs_bal, n_gt, n_ps, s_gt, s_ps = nnUNetTrainer_500epochs_PLBalanced.compute_balanced_probabilities(
        ids, labeled_ids=["g1", "g2"], unlabeled_ids=["p1", "p2", "p3", "p4"]
    )
    check(n_gt == 2 and n_ps == 3 and abs(s_gt - 0.5) < 1e-9 and abs(s_ps - 0.5) < 1e-9
          and np.allclose(probs_bal, [1 / 6, 0.25, 1 / 6, 1 / 6, 0.25]),
          "PLBalanced: sampling_probabilities persis 0.5 GT / 0.5 pseudo sesuai urutan identifiers")


def main(keep=False):
    tmp = Path(tempfile.mkdtemp(prefix="smoke_"))
    print("folder sementara:", tmp)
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
    from . import data, infer, install_trainers, prep_reuse, runlog, train
    import nibabel as nib
    import numpy as np

    config.DATASET, config.SPLITS, config.RESULTS = tmp / "dataset", tmp / "splits", tmp / "results"
    config.SPLIT = {"train": 8, "val": 2, "test": 2}
    config.N_LABELED = 4
    config.N_LABELED_10 = 2
    config.SOURCES = ("kits23",)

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

    try:
        step("pasang semua 7 trainer kustom ke paket nnunetv2")
        print(install_trainers.install())
        check(len(install_trainers.FILES) == 7 and install_trainers.stale() == [],
              "7 trainer kustom terpasang sama persis dengan code/")
        _unit_checks(check)

        os.environ.update({
            "STPP_TRAINER_EPOCHS": "3",
            "STPP_TRAINER_ITERS": "2",
            "STPP_TRAINER_VAL_ITERS": "1",
            "PLBAL_TRAINER_EPOCHS": "2",
            "PLBAL_TRAINER_ITERS": "2",
            "PLBAL_TRAINER_VAL_ITERS": "1",
            "SSL_TRAINER_EPOCHS": "2",
            "SSL_TRAINER_ITERS": "2",
            "SSL_TRAINER_VAL_ITERS": "1",
            "nnUNet_n_proc_DA": "2",
        })

        step("data sintetis -> dataset/")
        kits = tmp / "kits23" / "dataset"
        for i in range(12):
            (kits / f"case_{i:05d}").mkdir(parents=True)
            make_case(kits / f"case_{i:05d}" / "imaging.nii.gz", i, False, i % 2)
            make_case(kits / f"case_{i:05d}" / "segmentation.nii.gz", i, True, i % 2)
        rows = data.build_dataset_folder(kits, config.DATASET, log=lambda *_: None)
        data.compute_case_stats(config.DATASET, log=lambda *_: None)
        check(len(rows) == 12, "dataset/ berisi 12 CT sintetis")

        step("split dan subset berlabel 25% (4/4) & 10% (2/6)")
        summ = data.write_splits()
        data.write_labeled_10(seed=config.SEED)
        split, lab25 = data.load_splits(labels="25")
        _, lab10 = data.load_splits(labels="10")
        check(summ["train"][0] == 8 and len(lab25["labeled"]) == 4 and len(lab10["labeled"]) == 2 and len(lab10["unlabeled"]) == 6,
              "split 8/2/2, 25%=4/4, 10%=2/6")

        step("dataset nnU-Net 502 (plans), 501 (prep_reuse source), 507 (10persen) + isolasi test pred_inputs")
        folds = {
            "25persen": data.build_nnunet_dataset("25persen", data.members("25persen", split, lab25)),
            "100persen": data.build_nnunet_dataset("100persen", data.members("100persen", split, lab25)),
            "10persen": data.build_nnunet_dataset("10persen", data.members("10persen", split, lab10)),
        }
        pred_in = data.build_pred_inputs(split, lab10)
        check(set(pred_in) == {"val"} and not (Path(os.environ["nnUNet_raw"]) / "_pred_inputs" / "test").exists(),
              "build_pred_inputs() default HANYA membangun val (data test terisolasi)")
        src_plans = str(config.DATASETS["25persen"][0])
        np_arg = "2" if on_gpu else "1"
        sh("nnUNetv2_plan_and_preprocess", "-d", src_plans, "-c", config.NNUNET_CONFIG,
           "-npfp", np_arg, "-np", np_arg, "--verify_dataset_integrity")
        for key in ("100persen", "10persen"):
            did = str(config.DATASETS[key][0])
            sh("nnUNetv2_extract_fingerprint", "-d", did, "-np", np_arg)
            data.copy_dataset_json(key)
            sh("nnUNetv2_move_plans_between_datasets", "-s", src_plans, "-t", did, "-sp", config.PLANS, "-tp", config.PLANS)
            sh("nnUNetv2_preprocess", "-d", did, "-plans_name", config.PLANS, "-c", config.NNUNET_CONFIG, "-np", np_arg)
        for key in folds:
            data.write_splits_final(key, folds[key])

        def run_ok(scenario, resume=False, pretrain_ckpt=None):
            tag = f"{scenario} (resume)" if resume else scenario
            step(f"latih {tag}")
            check(train.check_ready(scenario, resume=resume, pretrain_ckpt=pretrain_ckpt) == [],
                  f"{tag}: prasyarat lengkap")
            rc = train.run(scenario, resume=resume, pretrain_ckpt=pretrain_ckpt)
            run = runlog.latest_run(scenario) if rc == 0 else None
            if rc != 0:
                latest_any = sorted((config.RESULTS / scenario).iterdir())[-1]
                print((latest_any / "stdout.log").read_text(errors="replace")[-3000:])
            check(rc == 0, f"{tag}: nnUNetv2_train selesai")
            files = {p.name for p in run.iterdir()}
            check({"run.json", "config.json", "stdout.log", "train_log.txt", "progress.png", "nnunet_val_summary.json"} <= files,
                  f"{tag}: berkas run lengkap")
            log = (run / "train_log.txt").read_text(errors="replace")
            check(not _has_nan_loss(log), f"{tag}: tidak ada NaN/Inf pada train_loss/val_loss")
            info = json.loads((run / "run.json").read_text(encoding="utf-8"))
            check(info["status"] == "done" and info["returncode"] == 0, f"{tag}: run.json status done")
            return run, Path(info["path_fold_dir"]), log

        # 1. S-10 dengan nnUNetTrainer_500epochs_STPP (3 epoch -> ckpt epoch 1, 2, final)
        run10, fd10, log10 = run_ok("2_10persen")
        for ck in ("checkpoint_stpp_1.pth", "checkpoint_stpp_2.pth", "checkpoint_final.pth"):
            check((fd10 / ck).exists(), f"STPP: {ck} tersimpan")
        check("checkpoint_stpp_1.pth pada epoch 1/3" in log10 and "checkpoint_stpp_2.pth pada epoch 2/3" in log10,
              "STPP: log penyimpanan epoch 1/3 dan 2/3")

        # 2. Alur stplusplus.py -> S-PLstab + S-PLrand + bangun pl_semua_10, plstab_10, pl_acak_10 via prep_reuse
        step("stplusplus.py: inferensi 3 ckpt + skor s_i + seleksi S-PLstab & S-PLrand + prep_reuse anti-cache basi")
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "3_pseudolabel"))
        import stplusplus
        stplusplus.SCENARIO = "2_10persen"
        stplusplus.RUN_ID = run10.name
        check(stplusplus.predict("unlabeled", batch=6) == 0, "S-PLstab predict 3 checkpoint unlabeled")
        for k in (1, 2, 3):
            pdir = stplusplus.pred_dir("unlabeled", k)
            check(len(list(pdir.glob("*.nii.gz"))) == 6 and len(list(pdir.glob("*.npz"))) == 0,
                  f"S-PLstab ckpt{k}: 6 mask .nii.gz, tanpa .npz")
        check(stplusplus.score("unlabeled") == 0, "S-PLstab hitung skor stabilitas s_i")
        check(stplusplus.dice("unlabeled") == 0, "S-PLstab hitung Dice M_i3")
        check(stplusplus.select(frac=0.5) == 0, "S-PLstab seleksi top 50% & S-PLrand 50% acak")
        check(stplusplus.report() == 0, "S-PLstab report")
        stpp_sel = json.loads((stplusplus.out_dir() / "selected_stpp.json").read_text(encoding="utf-8"))
        rand_sel = json.loads((stplusplus.out_dir() / "selected_rand.json").read_text(encoding="utf-8"))
        check(len(stpp_sel["selected"]) == 3 and len(rand_sel["selected"]) == 3, "S-PLstab & S-PLrand masing-masing 3/6 CT")

        pdir_m3 = stplusplus.pred_dir("unlabeled", 3)
        src_reuse = train.dataset_name(config.PREP_REUSE_SOURCE)
        for key, sel in (("pl_semua_10", None), ("plstab_10", stpp_sel["selected"]), ("pl_acak_10", rand_sel["selected"])):
            f_ds = data.build_nnunet_dataset(key, data.members(key, split, lab10, selected=sel), pseudo_dir=pdir_m3)
            did = str(config.DATASETS[key][0])
            sh("nnUNetv2_extract_fingerprint", "-d", did, "-np", np_arg)
            data.copy_dataset_json(key)
            sh("nnUNetv2_move_plans_between_datasets", "-s", src_plans, "-t", did, "-sp", config.PLANS, "-tp", config.PLANS)
            counts = prep_reuse.preprocess(src_reuse, train.dataset_name(key), n_proc=1, log=lambda *_: None)
            data.write_splits_final(key, f_ds)
            check(counts["gt"] == 2 + 2 and counts["pseudo"] == (6 if sel is None else 3),
                  f"prep_reuse {key}: {counts}")

        # Uji deteksi cache basi prep_reuse pada pl_semua_10 (simulasi pseudo-label M_i3 berubah)
        raw_508 = Path(os.environ["nnUNet_raw"]) / train.dataset_name("pl_semua_10")
        sample_unl = lab10["unlabeled"][0]
        lbl_path = raw_508 / "labelsTr" / f"{sample_unl}.nii.gz"
        orig_nii = nib.load(str(lbl_path))
        mod_arr = np.roll(np.asarray(orig_nii.dataobj), 3, axis=0)
        if np.array_equal(mod_arr, np.asarray(orig_nii.dataobj)):
            mod_arr = mod_arr.copy()
            mod_arr[10:20, 10:20, 10:20] = 1
        alt_file = tmp / f"{sample_unl}_alt.nii.gz"
        nib.save(nib.Nifti1Image(mod_arr.astype(np.uint8), orig_nii.affine), str(alt_file))
        lbl_path.unlink()
        os.link(alt_file, lbl_path)
        n_rebuilt = prep_reuse.preprocess(src_reuse, train.dataset_name("pl_semua_10"), n_proc=1, log=lambda *_: None)
        check(n_rebuilt == {"gt": 0, "pseudo": 1, "lewati": 9},
              f"prep_reuse anti-cache basi: kasus berubah wajib dipreprocess ulang ({n_rebuilt})")
        # Kembalikan ke M_i3 asli dari S-10 baru
        lbl_path.unlink()
        os.link(pdir_m3 / f"{sample_unl}.nii.gz", lbl_path)
        n_restored = prep_reuse.preprocess(src_reuse, train.dataset_name("pl_semua_10"), n_proc=1, log=lambda *_: None)
        check(n_restored == {"gt": 0, "pseudo": 1, "lewati": 9},
              f"prep_reuse pulihkan M_i3 asli: ({n_restored})")

        # 3. Offline Balanced 1:1 -> 3b_plstab_10 (nnUNetTrainer_500epochs_PLBalanced)
        _, fd_plstab, log_plstab = run_ok("3b_plstab_10")
        check("PLBalanced: 2 CT GT (sum_p=0.500000) + 3 CT pseudo-label (sum_p=0.500000)" in log_plstab,
              "3b_plstab_10: log PLBalanced verifikasi rasio GT:Pseudo = 0.5/0.5")
        check(infer.run("3b_plstab_10", "val") == 0, "3b_plstab_10: infer val lulus")

        # 4. Uji BCP fail-fast bila tanpa pretrain S-10 (baik lewat train.check_ready maupun nnUNetv2_train langsung)
        step("uji fail-fast BCP tanpa pretrain S-10")
        s10_ckpt = fd10 / "checkpoint_final.pth"
        s10_bak = fd10 / "checkpoint_final.pth.bak"
        s10_ckpt.rename(s10_bak)
        try:
            probs_missing = train.check_ready("4_bcp_10", resume=False)
            check(len(probs_missing) > 0 and "pretrain" in " ".join(probs_missing).lower(),
                  "4_bcp_10: train.check_ready fail-fast saat checkpoint S-10 belum ada")
            env_no_pre = config.child_env("4_bcp_10")
            env_no_pre.pop("SSL_PRETRAIN_CKPT", None)
            r_nopre = subprocess.run(
                config.resolve(train.train_cmd("4_bcp_10")),
                env=env_no_pre, capture_output=True, text=True,
            )
            check(r_nopre.returncode != 0 and "SSL_PRETRAIN_CKPT" in (r_nopre.stdout + r_nopre.stderr),
                  "4_bcp_10: nnUNetTrainerBCP fail-fast (RuntimeError) bila SSL_PRETRAIN_CKPT kosong")
        finally:
            s10_bak.rename(s10_ckpt)

        # 5. Online SSL lengan 10% di atas pl_semua_10 (508): BCP (auto-pretrain!), AD-MT, CPS
        #    + uji resume + uji fail-fast sidecar hilang + uji inferensi val
        for sc, sidecar, extra_files, expected_aug, expected_diag in (
            ("4_bcp_10", "checkpoint_final.pth.teacher", ("teacher_final.pth",),
             "unl_aug=tr_tf (sama dengan berlabel)", ("sup_loss=", "unsup_loss=", "hier_viol=", "pseudo_pos_km=")),
            ("5_admt_10", "checkpoint_final.pth.admt", ("teacher_1_final.pth", "teacher_2_final.pth"),
             "unl_aug=weak_tf (crop+mirror)", ("sup_loss=", "unsup_loss=", "conf_ratio=", "changed_ratio=", "disagreement=", "hier_viol=")),
            ("6_cps_10", "checkpoint_final.pth.b", ("model_B_final.pth",),
             "unl_aug=tr_tf (sama dengan berlabel)", ("sup_a=", "sup_b=", "cps_a=", "cps_b=", "disagreement=", "hier_viol=")),
        ):
            os.environ["SSL_TRAINER_EPOCHS"] = "2"
            # Untuk 4_bcp_10, sengaja pretrain_ckpt=None agar menguji auto-discovery dari 2_10persen!
            run_ssl, fd_ssl, log_ssl = run_ok(sc, pretrain_ckpt=None)
            check("SSL: 2 CT berlabel, 6 CT tanpa label, 2 CT val" in log_ssl,
                  f"{sc}: SSL_LABELED_JSON dinamis aktif (2 berlabel + 6 tanpa label)")
            check(expected_aug in log_ssl, f"{sc}: kebijakan augmentasi sesuai ({expected_aug})")
            check("fg_oversample=0.33 (probabilistic=False)" in log_ssl,
                  f"{sc}: oversampling foreground seragam bawaan nnU-Net (0.33, probabilistic=False)")
            check("unlabeled target dibuang di _PairedLoader" in log_ssl,
                  f"{sc}: _PairedLoader anti-kebocoran aktif")
            check("SSL_diag epoch=0:" in log_ssl and all(k in log_ssl for k in expected_diag),
                  f"{sc}: logging diagnostik per epoch lengkap ({', '.join(expected_diag)})")
            if sc == "4_bcp_10":
                check("BCP: bobot student & teacher diinisialisasi dari" in log_ssl,
                      "4_bcp_10: auto-pretrain dari checkpoint S-10 berhasil")
            for fn in ("checkpoint_final.pth", sidecar, *extra_files):
                check((fd_ssl / fn).exists(), f"{sc}: {fn} tersimpan")

            # Uji muat ulang checkpoint (--resume 1 epoch tambahan -> total 3 epoch)
            os.environ["SSL_TRAINER_EPOCHS"] = "3"
            _, fd_res, _ = run_ok(sc, resume=True)
            check((fd_res / "checkpoint_final.pth").exists(), f"{sc}: resume & checkpoint_final termuat/tersimpan")

            # Uji fail-fast saat sidecar dihapus lalu dicoba resume (--c)
            sc_path = fd_res / sidecar
            sc_bak = fd_res / (sidecar + ".bak")
            sc_path.rename(sc_bak)
            try:
                os.environ["SSL_TRAINER_EPOCHS"] = "4"
                env_res = config.child_env(sc)
                env_res.pop("SSL_PRETRAIN_CKPT", None)
                r_fail = subprocess.run(
                    config.resolve(train.train_cmd(sc, resume=True)),
                    env=env_res, capture_output=True, text=True,
                )
                combined = r_fail.stdout + r_fail.stderr
                check(r_fail.returncode != 0 and "FileNotFoundError" in combined,
                      f"{sc}: resume fail-fast (FileNotFoundError) bila sidecar {sidecar} hilang")
            finally:
                sc_bak.rename(sc_path)

            # Uji inferensi val dengan model evaluasi akhir (student untuk BCP/AD-MT, A untuk CPS)
            check(infer.run(sc, "val") == 0, f"{sc}: infer val lulus")
            pred_val = Path(os.environ["PREDICTIONS_DIR"]) / sc / runlog.latest_run(sc).name / "val"
            niis = list(pred_val.glob("*.nii.gz"))
            check(len(niis) == 2, f"{sc}: prediksi val menghasilkan 2 CT")
            seg = nib.load(str(niis[0])).get_fdata()
            check(set(seg.astype(int).ravel()) <= {0, 1, 2, 3}, f"{sc}: label prediksi valid 0-3")

        print("\nSMOKE TEST LULUS")
        return 0
    finally:
        if keep:
            print("folder sementara dipertahankan:", tmp)
        else:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main("--keep" in sys.argv))
