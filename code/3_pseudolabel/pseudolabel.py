"""Pseudo-label dari model 2_25persen (atau 2_10persen dengan --scenario): prediksi bertahap, skor u, Dice vs mask asli, seleksi 50%.

    Semua perintah menerima --scenario 2_25persen (bawaan) | 2_10persen; daftar CT tanpa label ikut skenarionya
    (labeled_25.json: 256 CT, labeled_10.json: 308 CT).

    python 3_pseudolabel/pseudolabel.py predict <val|unlabeled> [--batch 16]   # TTA mati + probabilitas; u per CT
    python 3_pseudolabel/pseudolabel.py dice <val|unlabeled>                   # Dice per CT vs mask asli
    python 3_pseudolabel/pseudolabel.py select                                 # 128 CT dengan u terkecil
    python 3_pseudolabel/pseudolabel.py report                                 # Spearman (val), terpilih vs terbuang

Dijalankan dari code/. Rumus (knowledge.md §3.5): untuk region r, U_r = #voxel 0,1 < p_r < 0,9; F_r = #voxel p_r >= 0,5;
u_r = U_r / F_r; u = (u_M + u_T) / 2; F_T = 0 -> skor terburuk (semua kasus KiTS23 punya tumor). Ambang dan 50% tetap.
File probabilitas (ratusan MB per CT) diproses per batch lalu dihapus; segmentasi (= pseudo-label) disimpan.
Keluaran ringan ke results/2_25persen/<run>/pseudolabel/; prediksi ke PREDICTIONS_DIR/2_25persen/<run>/<bagian>_notta/.
"""
import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, data, infer, runlog  # noqa: E402

SCENARIO = "2_25persen"   # diganti lewat --scenario
REGIONS = {"KM": 0, "M": 1, "T": 2}           # urutan kanal = urutan region di dataset.json["labels"]
REGION_LABELS = {"KM": (1, 2, 3), "M": (2, 3), "T": (2,)}
LO, HI, FG = 0.1, 0.9, 0.5


def run_dir():
    r = runlog.latest_run(SCENARIO)
    if r is None:
        raise SystemExit(f"{SCENARIO} belum punya run selesai")
    return r


def out_dir():
    d = run_dir() / "pseudolabel"
    d.mkdir(exist_ok=True)
    return d


def pred_dir(part):
    return infer.predictions_root() / SCENARIO / run_dir().name / f"{part}_notta"


def ids_of(part):
    split, lab = data.load_splits(labels=config.SCENARIOS[SCENARIO].get("labels", "25"))
    return {"val": split["val"], "unlabeled": lab["unlabeled"]}[part]


def read_csv(path):
    return {r["case_id"]: r for r in csv.DictReader(open(path))} if Path(path).exists() else {}


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in fields})


def u_score(probs):
    """probs: array (3, ...) sigmoid per region. Mengembalikan dict u_KM, u_M, u_T, F_*, u."""
    import numpy as np
    assert probs.shape[0] == 3, probs.shape
    out = {}
    for r, c in REGIONS.items():
        p = probs[c]
        U = int(np.count_nonzero((p > LO) & (p < HI)))
        F = int(np.count_nonzero(p >= FG))
        out[f"U_{r}"], out[f"F_{r}"] = U, F
        out[f"u_{r}"] = U / F if F else math.inf
    out["u"] = math.inf if out["F_T"] == 0 else (out["u_M"] + out["u_T"]) / 2
    return out


SCORE_FIELDS = ["case_id", "u", "u_KM", "u_M", "u_T", "U_KM", "F_KM", "U_M", "F_M", "U_T", "F_T"]


BIG = 250e6                      # voxel setelah resample ke spacing plans (sama dengan ~/nnunet/preprocess_resume.py)
TARGET_SPACING = (1.0, 0.78125, 0.78125)


def resampled_voxels(image_file):
    import nibabel as nib
    img = nib.load(str(image_file))
    n = 1.0
    for s, z, t in zip(img.shape[:3], img.header.get_zooms()[:3], TARGET_SPACING):
        n *= s * z / t
    return n


def predict(part, batch=16):
    """Prediksi per batch (TTA mati, probabilitas), hitung u, hapus probabilitas. Bisa dilanjutkan bila terputus."""
    import numpy as np
    pdir, scores_csv = pred_dir(part), out_dir() / f"u_{part}.csv"
    pdir.mkdir(parents=True, exist_ok=True)
    scores = read_csv(scores_csv)
    todo = [c for c in ids_of(part) if not (c in scores and (pdir / f"{c}.nii.gz").exists())]
    print(f"{part}: {len(ids_of(part))} CT, sudah {len(ids_of(part)) - len(todo)}, sisa {len(todo)}", flush=True)
    src = config.DATASET / "image"   # CT asli; dihardlink sebagai <id>_0000.nii.gz
    # CT besar (> BIG voxel setelah resample, mis. kits23_00223/00412) dikerjakan sendiri-sendiri dengan 1 proses
    # ekspor: dengan 2 proses, ekspor probabilitas kits23_00412 kena OOM kernel (2026-12-11 03:16).
    big = [c for c in todo if resampled_voxels(src / f"{c}.nii.gz") > BIG]
    small = [c for c in todo if c not in big]
    batches = [(small[b:b + batch], 2) for b in range(0, len(small), batch)] + [([c], 1) for c in big]
    print(f"{part}: {len(small)} CT kecil (2 proses), {len(big)} CT besar satu per satu (1 proses): {big}", flush=True)
    n_done = 0
    for ids, nproc in batches:
        tmp = pdir / "_in"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        for c in ids:
            os.link(src / f"{c}.nii.gz", tmp / f"{c}_0000.nii.gz")
        cmd = infer.predict_cmd(SCENARIO, tmp, pdir, "unlabeled", tta=False, probs=True) + ["-npp", str(nproc), "-nps", str(nproc)]
        rc = subprocess.run(config.resolve(cmd), env=config.child_env()).returncode
        if rc:
            raise SystemExit(f"nnUNetv2_predict gagal (exit {rc}) pada batch {ids}")
        for c in ids:
            with np.load(pdir / f"{c}.npz") as z:
                scores[c] = {"case_id": c, **u_score(z["probabilities"])}
            (pdir / f"{c}.npz").unlink()
            (pdir / f"{c}.pkl").unlink(missing_ok=True)
        shutil.rmtree(tmp, ignore_errors=True)
        write_csv(scores_csv, [scores[c] for c in ids_of(part) if c in scores], SCORE_FIELDS)
        n_done += len(ids)
        print(f"{part}: {n_done}/{len(todo)} selesai", flush=True)
    runlog.add_info(run_dir(), **{f"path_pred_{part}_notta": str(pdir)})
    return 0


def dice(part):
    """Dice per region per CT: prediksi (TTA mati) vs mask asli di dataset/segmentation."""
    import nibabel as nib
    import numpy as np
    pdir, rows = pred_dir(part), []
    for c in ids_of(part):
        pr = np.asarray(nib.load(str(pdir / f"{c}.nii.gz")).dataobj)
        gt = np.asarray(nib.load(str(config.DATASET / "segmentation" / f"{c}.nii.gz")).dataobj)
        assert pr.shape == gt.shape, (c, pr.shape, gt.shape)
        row = {"case_id": c}
        for r, labels in REGION_LABELS.items():
            a, g = np.isin(pr, labels), np.isin(gt, labels)
            s = int(a.sum()) + int(g.sum())
            row[f"dice_{r}"] = 2 * int((a & g).sum()) / s if s else 1.0
        rows.append(row)
    write_csv(out_dir() / f"dice_{part}.csv", rows, ["case_id", "dice_KM", "dice_M", "dice_T"])
    m = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in ("dice_KM", "dice_M", "dice_T")}
    print(f"Dice {part} (n={len(rows)}, TTA mati): {m}", flush=True)
    return 0


def select(frac=0.5):
    scores = read_csv(out_dir() / "u_unlabeled.csv")
    ids = ids_of("unlabeled")
    assert set(ids) <= set(scores), "skor u belum lengkap"
    ranked = sorted(ids, key=lambda c: (float(scores[c]["u"]), c))
    n = round(len(ids) * frac)
    sel = {"rule": f"u terkecil {frac:.0%} (knowledge.md §3.5)", "n": n, "selected": sorted(ranked[:n]),
           "discarded": sorted(ranked[n:]), "u_threshold": float(scores[ranked[n - 1]]["u"])}
    (out_dir() / "selected.json").write_text(json.dumps(sel, indent=1))
    print(f"terpilih {n}/{len(ids)}; u maks terpilih = {sel['u_threshold']:.4f}", flush=True)
    return 0


def report():
    import numpy as np
    from scipy.stats import spearmanr
    res = {}
    for part in ("val", "unlabeled"):
        s, d = read_csv(out_dir() / f"u_{part}.csv"), read_csv(out_dir() / f"dice_{part}.csv")
        ids = [c for c in ids_of(part) if c in s and c in d]
        if not ids:
            continue
        u = np.array([float(s[c]["u"]) for c in ids])
        u = np.where(np.isfinite(u), u, np.nanmax(u[np.isfinite(u)]) * 10)   # inf = terburuk (peringkat terakhir)
        dm = np.array([(float(d[c]["dice_M"]) + float(d[c]["dice_T"])) / 2 for c in ids])
        rho, p = spearmanr(u, dm)
        res[part] = {"n": len(ids), "spearman_u_vs_diceMT": round(float(rho), 3), "p": float(f"{p:.2g}"),
                     "dice_mean": {k: round(float(np.mean([float(d[c][k]) for c in ids])), 4)
                                   for k in ("dice_KM", "dice_M", "dice_T")},
                     "F_T_nol": int(sum(float(s[c]["F_T"]) == 0 for c in ids))}
    sel_file = out_dir() / "selected.json"
    if sel_file.exists() and "unlabeled" in res:
        sel = json.loads(sel_file.read_text())
        d = read_csv(out_dir() / "dice_unlabeled.csv")
        for grp in ("selected", "discarded"):
            res["unlabeled"][grp] = {k: round(float(np.mean([float(d[c][k]) for c in sel[grp]])), 4)
                                     for k in ("dice_KM", "dice_M", "dice_T")}
    (out_dir() / "report.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["predict", "dice", "select", "report"])
    ap.add_argument("part", nargs="?", choices=["val", "unlabeled"])
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--scenario", default="2_25persen", choices=[s for s in config.SCENARIOS if s.startswith("2_")])
    a = ap.parse_args()
    SCENARIO = a.scenario
    if a.cmd in ("predict", "dice") and not a.part:
        ap.error("butuh bagian: val atau unlabeled")
    sys.exit({"predict": lambda: predict(a.part, a.batch), "dice": lambda: dice(a.part),
              "select": select, "report": report}[a.cmd]())
