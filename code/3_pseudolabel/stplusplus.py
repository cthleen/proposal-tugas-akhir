"""S-PLstab (seleksi stabilitas 3-checkpoint adaptasi Tahap 1 ST++, Yang dkk., CVPR 2022, Pers. 4 hlm. 5)
dan kontrol acak S-PLrand untuk lengan 10%.

Dijalankan dari folder code/:
    python 3_pseudolabel/stplusplus.py predict <val|unlabeled> [--scenario 2_10persen] [--batch 16]
    python 3_pseudolabel/stplusplus.py score <val|unlabeled> [--scenario 2_10persen]
    python 3_pseudolabel/stplusplus.py dice <val|unlabeled> [--scenario 2_10persen]
    python 3_pseudolabel/stplusplus.py select [--scenario 2_10persen] [--frac 0.5] [--rand-seed SEED]
    python 3_pseudolabel/stplusplus.py report [--scenario 2_10persen]
    python 3_pseudolabel/stplusplus.py demo                       # uji mandiri sintetis

Mekanisme S-PLstab (adaptasi Tahap 1 ST++, tanpa Tahap 2 relabeling & tanpa Cutout SDA):
- Inferensi 3 checkpoint S-10 (checkpoint_stpp_1.pth, checkpoint_stpp_2.pth, checkpoint_final.pth) tanpa TTA,
  hanya menyimpan mask segmentasi .nii.gz (tanpa file probabilitas .npz).
- Hitung skor stabilitas per CT (Pers. 4 Yang dkk., 2022):
      s_i = meanIoU(M_i1, M_i3) + meanIoU(M_i2, M_i3)
  pada 3 region hierarkis KiTS23 (KM={1,2,3}, M={2,3}, T={2}) dengan konvensi IoU=0 saat kedua mask kosong,
  dan catat juga s_MT (rata-rata M & T) sebagai analisis sensitivitas.
- Pilih top 50% (154 CT) dengan s_i tertinggi untuk S-PLstab (selected_stpp.json) dan 50% acak dengan seed tetap
  untuk kontrol S-PLrand (selected_rand.json).
"""
import argparse
import csv
import json
import math
import os
import random
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, data, infer, runlog  # noqa: E402

SCENARIO = "2_10persen"
RUN_ID = None

CHECKPOINTS = {
    1: "checkpoint_stpp_1.pth",
    2: "checkpoint_stpp_2.pth",
    3: "checkpoint_final.pth",
}
REGION_LABELS = {"KM": (1, 2, 3), "M": (2, 3), "T": (2,)}
STABILITY_FIELDS = [
    "case_id", "s", "s_MT",
    "miou13", "miou23", "miou13_MT", "miou23_MT",
    "iou13_KM", "iou13_M", "iou13_T",
    "iou23_KM", "iou23_M", "iou23_T",
    "fg_voxels_3_T",
]

BIG = 250e6                      # ambang voxel resampled untuk 1 proses (cegah OOM CT besar)
TARGET_SPACING = (1.0, 0.78125, 0.78125)


def run_dir():
    if RUN_ID:
        r = config.RESULTS / SCENARIO / RUN_ID
        if not r.is_dir():
            raise SystemExit(f"folder run tidak ditemukan: {r}")
        return r
    r = runlog.latest_run(SCENARIO)
    if r is None:
        raise SystemExit(f"{SCENARIO} belum punya run selesai")
    return r


def out_dir():
    d = run_dir() / "stplusplus"
    d.mkdir(exist_ok=True)
    return d


def pred_dir(part, ckpt_idx):
    return infer.predictions_root() / SCENARIO / run_dir().name / f"stpp_{part}_ckpt{ckpt_idx}"


def ids_of(part):
    split, lab = data.load_splits(labels=config.SCENARIOS[SCENARIO].get("labels", "10"))
    return {"val": split["val"], "unlabeled": lab["unlabeled"]}[part]


def read_csv(path):
    return {r["case_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))} if Path(path).exists() else {}


def write_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def resampled_voxels(image_file):
    import nibabel as nib
    img = nib.load(str(image_file))
    n = 1.0
    for s, z, t in zip(img.shape[:3], img.header.get_zooms()[:3], TARGET_SPACING):
        n *= s * z / t
    return n


def region_iou(mask_a, mask_b, labels):
    """IoU biner untuk satu region hierarkis; 0.0 jika kedua mask kosong (target tidak terdeteksi)."""
    import numpy as np
    a = np.isin(mask_a, labels)
    b = np.isin(mask_b, labels)
    inter = int(np.count_nonzero(a & b))
    union = int(np.count_nonzero(a | b))
    return (inter / union) if union > 0 else 0.0


def stability_from_masks(m1, m2, m3):
    """Hitung skor stabilitas ST++ Pers. (4) dari 3 mask integer 3D (M_i1, M_i2, M_i3)."""
    import numpy as np
    assert m1.shape == m2.shape == m3.shape, (m1.shape, m2.shape, m3.shape)
    row = {}
    for k, m in ((1, m1), (2, m2)):
        for r, labels in REGION_LABELS.items():
            row[f"iou{k}3_{r}"] = round(region_iou(m, m3, labels), 6)
        row[f"miou{k}3"] = round((row[f"iou{k}3_KM"] + row[f"iou{k}3_M"] + row[f"iou{k}3_T"]) / 3.0, 6)
        row[f"miou{k}3_MT"] = round((row[f"iou{k}3_M"] + row[f"iou{k}3_T"]) / 2.0, 6)
    row["s"] = round(row["miou13"] + row["miou23"], 6)
    row["s_MT"] = round(row["miou13_MT"] + row["miou23_MT"], 6)
    row["fg_voxels_3_T"] = int(np.count_nonzero(np.isin(m3, REGION_LABELS["T"])))
    return row


def predict(part, batch=16, ckpts=(1, 2, 3)):
    """Inferensi 3 checkpoint S-10 tanpa TTA dan tanpa .npz (hanya .nii.gz). Bisa dilanjutkan bila terputus."""
    src = config.DATASET / "image"
    ids_all = ids_of(part)
    for idx in ckpts:
        ckpt_name = CHECKPOINTS[idx]
        pdir = pred_dir(part, idx)
        pdir.mkdir(parents=True, exist_ok=True)
        todo = [c for c in ids_all if not (pdir / f"{c}.nii.gz").exists()]
        print(f"[ckpt{idx}: {ckpt_name}] {part}: {len(ids_all)} CT, sudah {len(ids_all) - len(todo)}, sisa {len(todo)}",
              flush=True)
        big = [c for c in todo if resampled_voxels(src / f"{c}.nii.gz") > BIG]
        small = [c for c in todo if c not in big]
        batches = [(small[b:b + batch], 2) for b in range(0, len(small), batch)] + [([c], 1) for c in big]
        n_done = 0
        for ids, nproc in batches:
            tmp = pdir / "_in"
            shutil.rmtree(tmp, ignore_errors=True)
            tmp.mkdir()
            for c in ids:
                try:
                    os.link(src / f"{c}.nii.gz", tmp / f"{c}_0000.nii.gz")
                except OSError:
                    shutil.copy2(src / f"{c}.nii.gz", tmp / f"{c}_0000.nii.gz")
            cmd = infer.predict_cmd(SCENARIO, tmp, pdir, part, tta=False, probs=False, checkpoint=ckpt_name)
            cmd += ["-npp", str(nproc), "-nps", str(nproc)]
            rc = subprocess.run(config.resolve(cmd), env=config.child_env(SCENARIO)).returncode
            shutil.rmtree(tmp, ignore_errors=True)
            if rc:
                raise SystemExit(f"nnUNetv2_predict gagal (exit {rc}) pada ckpt{idx} batch {ids}")
            n_done += len(ids)
            print(f"[ckpt{idx}] {part}: {n_done}/{len(todo)} selesai", flush=True)
        runlog.add_info(run_dir(), **{f"path_stpp_{part}_ckpt{idx}": str(pdir)})
    return 0


def score(part):
    """Hitung skor stabilitas ST++ s_i untuk semua CT pada bagian val/unlabeled."""
    import nibabel as nib
    import numpy as np
    pdirs = {k: pred_dir(part, k) for k in (1, 2, 3)}
    rows = []
    for c in ids_of(part):
        masks = [np.asarray(nib.load(str(pdirs[k] / f"{c}.nii.gz")).dataobj) for k in (1, 2, 3)]
        rows.append({"case_id": c, **stability_from_masks(*masks)})
    csv_path = out_dir() / f"stability_{part}.csv"
    write_csv(csv_path, rows, STABILITY_FIELDS)
    mean_s = float(np.mean([r["s"] for r in rows])) if rows else 0.0
    mean_smt = float(np.mean([r["s_MT"] for r in rows])) if rows else 0.0
    print(f"ST++ stability {part} (n={len(rows)}): mean s={mean_s:.4f}, mean s_MT={mean_smt:.4f} -> {csv_path}",
          flush=True)
    return 0


def dice(part):
    """Dice per region per CT: mask checkpoint akhir M_i3 (TTA mati) vs mask asli di dataset/segmentation."""
    import nibabel as nib
    import numpy as np
    pdir = pred_dir(part, 3)
    rows = []
    for c in ids_of(part):
        pr = np.asarray(nib.load(str(pdir / f"{c}.nii.gz")).dataobj)
        gt = np.asarray(nib.load(str(config.DATASET / "segmentation" / f"{c}.nii.gz")).dataobj)
        assert pr.shape == gt.shape, (c, pr.shape, gt.shape)
        row = {"case_id": c}
        for r, labels in REGION_LABELS.items():
            a, g = np.isin(pr, labels), np.isin(gt, labels)
            s = int(a.sum()) + int(g.sum())
            row[f"dice_{r}"] = round(2.0 * int((a & g).sum()) / s, 6) if s else 1.0
        rows.append(row)
    csv_path = out_dir() / f"dice_{part}.csv"
    write_csv(csv_path, rows, ["case_id", "dice_KM", "dice_M", "dice_T"])
    m = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("dice_KM", "dice_M", "dice_T")}
    print(f"Dice M_i3 {part} (n={len(rows)}, TTA mati): {m} -> {csv_path}", flush=True)
    return 0


def select_stpp_from_scores(scores, ids, frac=0.5, score_col="s"):
    """Pilih top frac CT dengan skor stabilitas tertinggi (deterministic tie-break case_id)."""
    assert set(ids) <= set(scores), "skor stabilitas belum lengkap"
    ranked = sorted(ids, key=lambda c: (-float(scores[c][score_col]), c))
    n = round(len(ids) * frac)
    return {
        "rule": f"S-PLstab (adaptasi Tahap 1 ST++) top {frac:.0%} tertinggi menurut {score_col} (Yang dkk., CVPR 2022, Pers. 4)",
        "score_col": score_col,
        "frac": frac,
        "n": n,
        "s_threshold": float(scores[ranked[n - 1]][score_col]) if n > 0 else None,
        "selected": sorted(ranked[:n]),
        "discarded": sorted(ranked[n:]),
    }


def select_random_ids(ids, frac=0.5, seed=42):
    """Pilih frac CT secara acak deterministik untuk kontrol metodologis S-PLrand."""
    pool = sorted(ids)
    rng = random.Random(seed)
    rng.shuffle(pool)
    n = round(len(pool) * frac)
    return {
        "rule": f"kontrol acak {frac:.0%} (S-PLrand, seed={seed})",
        "seed": seed,
        "frac": frac,
        "n": n,
        "selected": sorted(pool[:n]),
        "discarded": sorted(pool[n:]),
    }


def select(frac=0.5, score_col="s", rand_seed=None):
    """Tulis selected_stpp.json (top 50% ST++) dan selected_rand.json (50% acak S-PLrand)."""
    scores = read_csv(out_dir() / "stability_unlabeled.csv")
    ids = ids_of("unlabeled")
    stpp = select_stpp_from_scores(scores, ids, frac=frac, score_col=score_col)
    if rand_seed is None:
        rand_seed = config.SCENARIOS[SCENARIO].get("seed", config.SEED)
    rand = select_random_ids(ids, frac=frac, seed=rand_seed)
    (out_dir() / "selected_stpp.json").write_text(json.dumps(stpp, indent=1), encoding="utf-8")
    (out_dir() / "selected_rand.json").write_text(json.dumps(rand, indent=1), encoding="utf-8")
    print(f"ST++ terpilih {stpp['n']}/{len(ids)} ({score_col} >= {stpp['s_threshold']:.4f})", flush=True)
    print(f"PLrand terpilih {rand['n']}/{len(ids)} (seed={rand_seed})", flush=True)
    return 0


def tumor_diameter_cm(volume_ml):
    """Diameter bola ekuivalen (cm) dari volume tumor (mL = cm^3): d = 2 * (3V / 4pi)^(1/3)."""
    if volume_ml <= 0:
        return 0.0
    return 2.0 * ((3.0 * volume_ml) / (4.0 * math.pi)) ** (1.0 / 3.0)


def tumor_size_summary(case_ids, stats):
    """Ringkasan distribusi ukuran tumor (T1a <=4cm, T1b 4-7cm, >7cm) untuk daftar case_id."""
    import numpy as np
    present = [c for c in case_ids if c in stats]
    if not present:
        return None
    vols = [float(stats[c]["tumor_ml"]) for c in present]
    diams = [tumor_diameter_cm(v) for v in vols]
    return {
        "n": len(present),
        "d_le_4cm": int(sum(d <= 4.0 for d in diams)),
        "d_4_to_7cm": int(sum(4.0 < d <= 7.0 for d in diams)),
        "d_gt_7cm": int(sum(d > 7.0 for d in diams)),
        "tumor_ml_median": round(float(np.median(vols)), 2),
        "tumor_ml_mean": round(float(np.mean(vols)), 2),
        "has_cyst": int(sum(int(stats[c]["has_cyst"]) for c in present)),
    }


def _partial_spearman(x, y, z):
    """Korelasi Spearman parsial antara x dan y dengan mengendalikan kovariat z (residualisasi peringkat)."""
    import numpy as np
    from scipy.stats import pearsonr, rankdata
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z)
    A = np.column_stack([rz, np.ones_like(rz)])
    res_x = rx - A @ np.linalg.lstsq(A, rx, rcond=None)[0]
    res_y = ry - A @ np.linalg.lstsq(A, ry, rcond=None)[0]
    if np.allclose(res_x, 0) or np.allclose(res_y, 0):
        return None, None
    rho, p = pearsonr(res_x, res_y)
    if math.isnan(rho) or math.isnan(p):
        return None, None
    return round(float(rho), 4), float(f"{p:.2g}")


def report():
    """Analisis kualitas seleksi ST++ & S-PLrand: Spearman s_i vs Dice, terpilih vs terbuang, ukuran tumor."""
    import numpy as np
    from scipy.stats import spearmanr

    stats = data.load_stats() if (config.DATASET / "case_stats.csv").exists() else {}
    res = {"scenario": SCENARIO, "run": run_dir().name}
    for part in ("val", "unlabeled"):
        s_map = read_csv(out_dir() / f"stability_{part}.csv")
        d_map = read_csv(out_dir() / f"dice_{part}.csv")
        ids = [c for c in ids_of(part) if c in s_map and c in d_map]
        if not ids:
            continue
        s_vec = np.array([float(s_map[c]["s"]) for c in ids])
        smt_vec = np.array([float(s_map[c]["s_MT"]) for c in ids])
        d_km = np.array([float(d_map[c]["dice_KM"]) for c in ids])
        d_m = np.array([float(d_map[c]["dice_M"]) for c in ids])
        d_t = np.array([float(d_map[c]["dice_T"]) for c in ids])
        d_mt = 0.5 * (d_m + d_t)
        d_3 = (d_km + d_m + d_t) / 3.0

        def _corr(a, b):
            if np.all(a == a[0]) or np.all(b == b[0]):
                return {"rho": None, "p": None}
            rho, p = spearmanr(a, b)
            if math.isnan(rho) or math.isnan(p):
                return {"rho": None, "p": None}
            return {"rho": round(float(rho), 4), "p": float(f"{p:.2g}")}

        part_res = {
            "n": len(ids),
            "spearman_s_vs_dice3": _corr(s_vec, d_3),
            "spearman_s_vs_diceMT": _corr(s_vec, d_mt),
            "spearman_s_vs_diceT": _corr(s_vec, d_t),
            "spearman_sMT_vs_diceMT": _corr(smt_vec, d_mt),
            "spearman_sMT_vs_diceT": _corr(smt_vec, d_t),
            "dice_mean": {
                "dice_KM": round(float(d_km.mean()), 4),
                "dice_M": round(float(d_m.mean()), 4),
                "dice_T": round(float(d_t.mean()), 4),
            },
            "fg_voxels_3_T_zero": int(sum(int(float(s_map[c]["fg_voxels_3_T"])) == 0 for c in ids)),
        }
        if all(c in stats for c in ids) and len(ids) >= 4:
            vol = np.array([float(stats[c]["tumor_ml"]) for c in ids])
            rho_p, p_p = _partial_spearman(s_vec, d_t, vol)
            part_res["partial_spearman_s_vs_diceT_ctrl_vol"] = {"rho": rho_p, "p": p_p}
        res[part] = part_res

    d_unl = read_csv(out_dir() / "dice_unlabeled.csv")
    for name, fname in (("stpp", "selected_stpp.json"), ("rand", "selected_rand.json")):
        sel_file = out_dir() / fname
        if not sel_file.exists():
            continue
        sel = json.loads(sel_file.read_text(encoding="utf-8"))
        grp_out = {}
        for grp in ("selected", "discarded"):
            g_ids = sel[grp]
            entry = {"n": len(g_ids)}
            if d_unl and all(c in d_unl for c in g_ids):
                entry["dice_mean"] = {
                    k: round(float(np.mean([float(d_unl[c][k]) for c in g_ids])), 4)
                    for k in ("dice_KM", "dice_M", "dice_T")
                }
            if stats:
                entry["tumor_size"] = tumor_size_summary(g_ids, stats)
            grp_out[grp] = entry
        res[f"selection_{name}"] = grp_out

    report_path = out_dir() / "report.json"
    report_path.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1), flush=True)
    return 0


def _demo():
    """Uji mandiri sintetis untuk perhitungan IoU, skor stabilitas s_i, seleksi ST++/PLrand, dan report."""
    import tempfile
    import nibabel as nib
    import numpy as np

    global SCENARIO, RUN_ID
    old_dataset, old_splits, old_results = config.DATASET, config.SPLITS, config.RESULTS
    old_pred_env = os.environ.get("PREDICTIONS_DIR")
    old_sc, old_run = SCENARIO, RUN_ID
    try:
        with tempfile.TemporaryDirectory(prefix="stpp_demo_") as tmp:
            tmp = Path(tmp)
            config.DATASET = tmp / "dataset"
            config.SPLITS = tmp / "splits"
            config.RESULTS = tmp / "results"
            os.environ["PREDICTIONS_DIR"] = str(tmp / "predictions")
            SCENARIO = "2_10persen"
            RUN_ID = None

            # Uji unit region_iou & stability_from_masks
            a = np.zeros((8, 8, 8), np.uint8)
            a[1:6, 1:6, 1:6] = 1
            a[2:5, 2:5, 2:5] = 2
            a[5:6, 1:3, 1:3] = 3
            s_ident = stability_from_masks(a, a, a)
            assert abs(s_ident["s"] - 2.0) < 1e-6 and abs(s_ident["s_MT"] - 2.0) < 1e-6, s_ident
            zero = np.zeros_like(a)
            s_zero = stability_from_masks(zero, zero, zero)
            assert s_zero["s"] == 0.0 and s_zero["fg_voxels_3_T"] == 0, s_zero

            # Buat 6 CT unlabeled + 2 CT val sintetis + case_stats.csv + run selesai
            unl_ids = [f"kits23_{i:05d}" for i in range(6)]
            val_ids = [f"kits23_{100 + i:05d}" for i in range(2)]
            lab_ids = ["kits23_00099"]
            config.SPLITS.mkdir(parents=True)
            (config.SPLITS / "split.json").write_text(
                json.dumps({"train": lab_ids + unl_ids, "val": val_ids, "test": []}), encoding="utf-8")
            (config.SPLITS / "labeled_10.json").write_text(
                json.dumps({"labeled": lab_ids, "unlabeled": unl_ids}), encoding="utf-8")

            seg_dir = config.DATASET / "segmentation"
            seg_dir.mkdir(parents=True)
            stats_rows = []
            run = runlog.new_run("2_10persen", {"demo": True})
            runlog.finish_run(run, "done", returncode=0)

            aff = np.eye(4)
            for part, ids in (("unlabeled", unl_ids), ("val", val_ids)):
                for k in (1, 2, 3):
                    pred_dir(part, k).mkdir(parents=True, exist_ok=True)
                for idx, cid in enumerate(ids):
                    gt = np.zeros((10, 10, 10), np.uint8)
                    gt[1:8, 1:8, 1:8] = 1
                    gt[2:6, 2:6, 2:6] = 2
                    if idx % 2 == 0:
                        gt[6:8, 6:8, 6:8] = 3
                    nib.save(nib.Nifti1Image(gt, aff), str(seg_dir / f"{cid}.nii.gz"))
                    # Kasus dengan idx kecil dibuat stabil + akurat; idx besar dibuat bergeser (tidak stabil)
                    m3 = np.roll(gt, shift=idx % 3, axis=0)
                    m2 = np.roll(m3, shift=1 if idx >= 3 else 0, axis=1)
                    m1 = np.roll(m3, shift=2 if idx >= 3 else 0, axis=2)
                    for k, m in ((1, m1), (2, m2), (3, m3)):
                        nib.save(nib.Nifti1Image(m, aff), str(pred_dir(part, k) / f"{cid}.nii.gz"))
                    stats_rows.append({
                        "case_id": cid, "source": "kits23",
                        "kidney_ml": 150.0, "tumor_ml": float(5.0 + 40.0 * idx),
                        "cyst_ml": 2.0 if idx % 2 == 0 else 0.0, "has_cyst": int(idx % 2 == 0),
                    })
            write_csv(config.DATASET / "case_stats.csv", stats_rows,
                      ["case_id", "source", "kidney_ml", "tumor_ml", "cyst_ml", "has_cyst"])

            assert score("unlabeled") == 0 and score("val") == 0
            assert dice("unlabeled") == 0 and dice("val") == 0
            assert select(frac=0.5) == 0
            stpp_sel = json.loads((out_dir() / "selected_stpp.json").read_text(encoding="utf-8"))
            rand_sel = json.loads((out_dir() / "selected_rand.json").read_text(encoding="utf-8"))
            assert stpp_sel["selected"] == unl_ids[:3], stpp_sel["selected"]
            assert len(rand_sel["selected"]) == 3 and len(rand_sel["discarded"]) == 3
            # Determinisme S-PLrand
            assert select_random_ids(unl_ids, 0.5, seed=42) == select_random_ids(unl_ids, 0.5, seed=42)
            assert report() == 0
            rep = json.loads((out_dir() / "report.json").read_text(encoding="utf-8"))
            assert rep["selection_stpp"]["selected"]["dice_mean"]["dice_T"] >= rep["selection_stpp"]["discarded"]["dice_mean"]["dice_T"]
            assert rep["selection_stpp"]["selected"]["tumor_size"]["n"] == 3
    finally:
        config.DATASET, config.SPLITS, config.RESULTS = old_dataset, old_splits, old_results
        if old_pred_env is None:
            os.environ.pop("PREDICTIONS_DIR", None)
        else:
            os.environ["PREDICTIONS_DIR"] = old_pred_env
        SCENARIO, RUN_ID = old_sc, old_run
    print("stplusplus OK")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["predict", "score", "dice", "select", "report", "demo"])
    ap.add_argument("part", nargs="?", choices=["val", "unlabeled"])
    ap.add_argument("--scenario", default="2_10persen", choices=[s for s in config.SCENARIOS if s.startswith("2_")])
    ap.add_argument("--run", default=None, help="ID folder run tertentu (opsional; default run selesai terbaru)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--ckpts", type=int, nargs="+", default=[1, 2, 3], choices=[1, 2, 3])
    ap.add_argument("--frac", type=float, default=0.5)
    ap.add_argument("--score", dest="score_col", default="s", choices=["s", "s_MT"])
    ap.add_argument("--rand-seed", type=int, default=None)
    a = ap.parse_args()
    SCENARIO, RUN_ID = a.scenario, a.run
    if a.cmd in ("predict", "score", "dice") and not a.part:
        ap.error("butuh bagian: val atau unlabeled")
    sys.exit({
        "predict": lambda: predict(a.part, a.batch, tuple(a.ckpts)),
        "score": lambda: score(a.part),
        "dice": lambda: dice(a.part),
        "select": lambda: select(a.frac, a.score_col, a.rand_seed),
        "report": report,
        "demo": _demo,
    }[a.cmd]())
