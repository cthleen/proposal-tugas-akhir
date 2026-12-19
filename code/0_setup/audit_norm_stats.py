"""Audit CPU konstanta normalisasi CT foreground (HU) antara subset 34 CT berlabel per seed vs plans Dataset502.

Digunakan untuk mencatat secara kuantitatif (dalam Hounsfield Units / HU) selisih keempat konstanta normalisasi
nnU-Net (`mean`, `std`, `percentile_00_5`, `percentile_99_5`) antara:
  - 34 CT berlabel masing-masing subset lengan 10% (seed 42, 8760, 432) dari `splits/labeled_10*.json`, dan
  - plans bersama `Dataset502_KiTS23_25persen/nnUNetPlans.json` (86 CT berlabel + 73 val, atau plans yang ditunjuk).

TIDAK PERNAH menyentuh 74 CT holdout uji (`split["test"]`).

Penggunaan (dari folder code/):
    python 0_setup/audit_norm_stats.py                         # jalankan audit dari dataset/ atau KITS23_DIR
    python 0_setup/audit_norm_stats.py --plans-json PATH --out results/norm_audit.json
    python 0_setup/audit_norm_stats.py demo                    # uji mandiri sintetis (CPU cepat)
"""
import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config  # noqa: E402

STAT_KEYS = ("mean", "std", "percentile_00_5", "percentile_99_5")


def _resolve_case_paths(case_id, dataset_dir=None, kits_dir=None):
    """Temukan pasangan (image_path, seg_path) dari dataset/ atau KITS23_DIR (case_XXXXX/)."""
    if dataset_dir is not None:
        dd = Path(dataset_dir)
        img = dd / "image" / f"{case_id}.nii.gz"
        seg = dd / "segmentation" / f"{case_id}.nii.gz"
        if img.is_file() and seg.is_file():
            return img, seg
    if kits_dir is not None:
        kd = Path(kits_dir)
        raw_id = case_id.replace("kits23_", "case_", 1) if case_id.startswith("kits23_") else case_id
        img = kd / raw_id / "imaging.nii.gz"
        seg = kd / raw_id / "segmentation.nii.gz"
        if img.is_file() and seg.is_file():
            return img, seg
    raise FileNotFoundError(
        f"CT/segmentasi untuk {case_id} tidak ditemukan di dataset_dir={dataset_dir} maupun kits_dir={kits_dir}"
    )


def compute_foreground_hu_stats(case_ids, dataset_dir=None, kits_dir=None):
    """Hitung statistik foreground HU (seg > 0) pada gabungan seluruh voxel foreground dari `case_ids`."""
    import nibabel as nib

    fg_chunks = []
    n_cases = 0
    for cid in case_ids:
        img_p, seg_p = _resolve_case_paths(cid, dataset_dir=dataset_dir, kits_dir=kits_dir)
        seg = np.asarray(nib.load(str(seg_p)).dataobj)
        mask = seg > 0
        if not np.any(mask):
            continue
        img = np.asarray(nib.load(str(img_p)).dataobj, dtype=np.float32)
        fg_chunks.append(img[mask].astype(np.float32, copy=False))
        n_cases += 1
    if not fg_chunks:
        raise RuntimeError("Tidak ada voxel foreground ditemukan pada daftar kasus yang diaudit")
    fg = np.concatenate(fg_chunks)
    p005, p50, p995 = np.percentile(fg, [0.5, 50.0, 99.5])
    return {
        "n_cases": n_cases,
        "n_fg_voxels": int(fg.size),
        "mean": round(float(np.mean(fg)), 4),
        "std": round(float(np.std(fg)), 4),
        "median": round(float(p50), 4),
        "percentile_00_5": round(float(p005), 4),
        "percentile_99_5": round(float(p995), 4),
    }


def load_plans_stats(plans_json):
    """Baca `foreground_intensity_properties_per_channel['0']` dari nnUNetPlans.json."""
    plans = json.loads(Path(plans_json).read_text(encoding="utf-8"))
    props = plans.get("foreground_intensity_properties_per_channel", {})
    ch0 = props.get("0") or props.get(0)
    if not isinstance(ch0, dict):
        raise KeyError(f"foreground_intensity_properties_per_channel['0'] tidak ditemukan di {plans_json}")
    return {k: round(float(ch0[k]), 4) for k in STAT_KEYS}


def default_plans_502():
    pre = os.environ.get("nnUNet_preprocessed")
    if not pre:
        return None
    did, name = config.DATASETS[config.PLANS_SOURCE]
    p = Path(pre) / f"Dataset{did:03d}_{name}" / f"{config.PLANS}.json"
    return p if p.is_file() else None


def compare_to_plans(stats, ref_plans):
    """Hitung selisih (stats - ref_plans) dalam HU."""
    return {f"delta_{k}_hu": round(float(stats[k]) - float(ref_plans[k]), 4) for k in STAT_KEYS}


def audit_seeds(seeds=config.SEEDS_10, splits_dir=None, dataset_dir=None, kits_dir=None, plans_json=None):
    """Audit statistik foreground HU untuk semua seed lengan 10% dan bandingkan dengan plans Dataset502."""
    splits_dir = Path(splits_dir or config.SPLITS)
    dataset_dir = Path(dataset_dir) if dataset_dir is not None else config.DATASET
    kits_dir = Path(kits_dir) if kits_dir is not None else (
        config.KITS23_DIR if str(config.KITS23_DIR) != config.KITS23_PLACEHOLDER else None
    )
    plans_path = Path(plans_json) if plans_json else default_plans_502()
    ref_plans = load_plans_stats(plans_path) if plans_path and plans_path.is_file() else None

    results = {
        "plans_json": str(plans_path) if plans_path else None,
        "plans_502": ref_plans,
        "seeds": {},
    }
    for seed in seeds:
        key = "10" if seed == config.SEED else f"10_s{seed}"
        lab_file = splits_dir / config.LABEL_FILES[key]
        if not lab_file.is_file():
            raise FileNotFoundError(f"File split tidak ditemukan: {lab_file}")
        lab_ids = json.loads(lab_file.read_text(encoding="utf-8"))["labeled"]
        st = compute_foreground_hu_stats(lab_ids, dataset_dir=dataset_dir, kits_dir=kits_dir)
        entry = {"label_file": lab_file.name, "stats": st}
        if ref_plans is not None:
            entry["delta_vs_502"] = compare_to_plans(st, ref_plans)
        results["seeds"][str(seed)] = entry
    return results


def format_markdown_table(report):
    lines = [
        "| Sumber | n CT | mean (HU) | std (HU) | p0.5 (HU) | p99.5 (HU) | d_mean | d_std | d_p0.5 | d_p99.5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ref = report.get("plans_502")
    if ref:
        lines.append(
            f"| Dataset502 plans | — | {ref['mean']:.2f} | {ref['std']:.2f} | "
            f"{ref['percentile_00_5']:.2f} | {ref['percentile_99_5']:.2f} | 0.00 | 0.00 | 0.00 | 0.00 |"
        )
    for seed, entry in report["seeds"].items():
        st = entry["stats"]
        d = entry.get("delta_vs_502")
        if d:
            d_str = (
                f"{d['delta_mean_hu']:+.2f} | {d['delta_std_hu']:+.2f} | "
                f"{d['delta_percentile_00_5_hu']:+.2f} | {d['delta_percentile_99_5_hu']:+.2f}"
            )
        else:
            d_str = "— | — | — | —"
        lines.append(
            f"| S-10 seed {seed} | {st['n_cases']} | {st['mean']:.2f} | {st['std']:.2f} | "
            f"{st['percentile_00_5']:.2f} | {st['percentile_99_5']:.2f} | {d_str} |"
        )
    return "\n".join(lines)


def _demo():
    """Uji mandiri sintetis untuk perhitungan mean/std/p0.5/p99.5 foreground HU dan perbandingan plans Dataset502."""
    import nibabel as nib

    with tempfile.TemporaryDirectory(prefix="audit_norm_demo_") as tmp:
        tmp = Path(tmp)
        ds = tmp / "dataset"
        sp = tmp / "splits"
        (ds / "image").mkdir(parents=True)
        (ds / "segmentation").mkdir(parents=True)
        sp.mkdir(parents=True)

        aff = np.eye(4)
        # 6 CT sintetis dengan intensitas foreground terukur
        for i in range(6):
            cid = f"kits23_{i:05d}"
            img = np.full((8, 8, 8), -900.0, dtype=np.int16)
            seg = np.zeros((8, 8, 8), dtype=np.uint8)
            # Foreground 4x4x4 = 64 voxel, nilai HU bergeser per kasus
            fg_vals = np.linspace(20 + 5 * i, 180 + 5 * i, 64, dtype=np.float32).round().astype(np.int16)
            img[2:6, 2:6, 2:6] = fg_vals.reshape(4, 4, 4)
            seg[2:6, 2:6, 2:6] = 1
            seg[3:5, 3:5, 3:5] = 2
            nib.save(nib.Nifti1Image(img, aff), str(ds / "image" / f"{cid}.nii.gz"))
            nib.save(nib.Nifti1Image(seg, aff), str(ds / "segmentation" / f"{cid}.nii.gz"))

        # 3 subset seed sintetis
        seed_map = {
            42: ("labeled_10.json", ["kits23_00000", "kits23_00001"]),
            8760: ("labeled_10_s8760.json", ["kits23_00002", "kits23_00003"]),
            432: ("labeled_10_s432.json", ["kits23_00004", "kits23_00005"]),
        }
        for seed, (fname, ids) in seed_map.items():
            (sp / fname).write_text(json.dumps({"seed": seed, "labeled": ids, "unlabeled": []}), encoding="utf-8")

        plans_path = tmp / "nnUNetPlans.json"
        plans_path.write_text(json.dumps({
            "dataset_name": "Dataset502_KiTS23_25persen",
            "foreground_intensity_properties_per_channel": {
                "0": {"mean": 110.0, "std": 47.0, "percentile_00_5": 25.0, "percentile_99_5": 195.0}
            },
        }), encoding="utf-8")

        rep = audit_seeds(seeds=(42, 8760, 432), splits_dir=sp, dataset_dir=ds, kits_dir=None, plans_json=plans_path)
        assert set(rep["seeds"]) == {"42", "8760", "432"}
        # Cek mean meningkat monoton dari seed 42 -> 8760 -> 432
        m42 = rep["seeds"]["42"]["stats"]["mean"]
        m8760 = rep["seeds"]["8760"]["stats"]["mean"]
        m432 = rep["seeds"]["432"]["stats"]["mean"]
        assert m42 < m8760 < m432, (m42, m8760, m432)
        assert abs(rep["seeds"]["42"]["delta_vs_502"]["delta_mean_hu"] - (m42 - 110.0)) < 1e-3
        # Pastikan nilai latar belakang (-900 HU) tidak masuk statistik foreground
        assert rep["seeds"]["42"]["stats"]["percentile_00_5"] > 0.0
        table = format_markdown_table(rep)
        assert "Dataset502 plans" in table and "S-10 seed 8760" in table
    print("audit_norm_stats OK")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        sys.exit(_demo())
    ap = argparse.ArgumentParser(description="Audit konstanta normalisasi foreground HU 34 CT/seed vs plans Dataset502")
    ap.add_argument("--dataset-dir", default=None, help="Folder dataset/ berisi image/ dan segmentation/")
    ap.add_argument("--kits-dir", default=None, help="Alternatif: folder KITS23_DIR berisi case_XXXXX/")
    ap.add_argument("--splits-dir", default=None, help="Folder splits/ berisi labeled_10*.json")
    ap.add_argument("--plans-json", default=None, help="Path ke Dataset502 nnUNetPlans.json")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(config.SEEDS_10))
    ap.add_argument("--out", default=None, help="Opsional: simpan laporan JSON ke file ini")
    a = ap.parse_args()
    rep = audit_seeds(
        seeds=tuple(a.seeds),
        splits_dir=a.splits_dir,
        dataset_dir=a.dataset_dir,
        kits_dir=a.kits_dir,
        plans_json=a.plans_json,
    )
    print(format_markdown_table(rep))
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
        print(f"\nLaporan disimpan ke {a.out}")
