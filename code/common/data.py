"""Data: folder dataset/ (image/ dan segmentation/), statistik per CT, split, subset berlabel, dataset nnU-Net.

    python -m common.data build [workers]           # isi dataset/ dari config.KITS23_DIR (case_XXXXX/imaging.nii.gz,
                                                    # segmentation.nii.gz); hardlink bila satu disk, kalau tidak disalin.
                                                    # RCC-AID (opsional) hanya bila config.RCCAID_DIR diisi.
    python -m common.data stats                     # dataset/case_stats.csv (volume tumor/kista per CT)
    python -m common.data split                     # splits/split.json dan splits/labeled_25.json

Uji mandiri (data sintetis): dari folder code/, jalankan  python -m common.data
"""
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from . import config

ORIENT = ("I", "P", "L")  # orientasi semua CT KiTS23; RCC-AID (LPS, RAS, LSA) disamakan ke sini
DATASET_JSON = {
    "channel_names": {"0": "CT"},
    "labels": {"background": 0, "kidney_and_masses": [1, 2, 3], "masses": [2, 3], "tumor": 2},
    "regions_class_order": [1, 3, 2],  # ginjal=1, lalu massa=3 (kista), lalu tumor=2 menimpa
    "file_ending": ".nii.gz",
}


# ---------- dataset/ ----------

def _link_or_copy(src, dst):
    dst = Path(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)  # hardlink: tanpa ruang tambahan bila satu disk
    except OSError:
        shutil.copy2(src, dst)


def _place(src, dst):
    """Taruh src di dst dengan orientasi IPL (hardlink bila sudah IPL). Mengembalikan kode orientasi asal."""
    import nibabel as nib
    from nibabel import orientations as o
    src, dst = Path(src), Path(dst)
    img = nib.load(str(src))
    orig = "".join(nib.aff2axcodes(img.affine))
    if dst.exists():
        return orig
    if orig == "".join(ORIENT):
        _link_or_copy(src, dst)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        t = o.ornt_transform(o.io_orientation(img.affine), o.axcodes2ornt(ORIENT))
        tmp = dst.with_name("_tmp_" + dst.name)  # tulis dulu ke file sementara supaya tidak ada file setengah jadi
        nib.save(img.as_reoriented(t), str(tmp))
        os.replace(tmp, dst)
    return orig


def _place_job(job):
    return _place(*job)


def build_dataset_folder(kits_dir=None, dest=None, log=print, workers=1, rcc_dir=None):
    """Isi dest/image dan dest/segmentation (nama file sama) dan dest/manifest.csv. Bisa diulang (melanjutkan).

    kits_dir: folder KiTS23 asli berisi case_XXXXX/{imaging,segmentation}.nii.gz (default config.KITS23_DIR).
    rcc_dir (opsional): folder RCC-AID berisi images/ dan annotations/. workers > 1: reorientasi RCC-AID
    (lambat, ±1 menit per CT) dijalankan paralel.
    """
    import nibabel as nib
    kits_dir, dest = Path(kits_dir or config.KITS23_DIR), Path(dest or config.DATASET)
    cases = sorted(p for p in kits_dir.glob("case_*") if (p / "imaging.nii.gz").exists()) if kits_dir.is_dir() else []
    if not cases:
        raise FileNotFoundError(f"tidak ada case_*/imaging.nii.gz di {kits_dir}: isi KITS23_DIR di code/common/config.py "
                                "(atau variabel lingkungan KITS23_DIR) dengan folder yang berisi case_00000, case_00001, ...")
    jobs = []  # (case_id, source, patient_id, image, segmentation)
    for p in cases:
        cid = "kits23_" + p.name.split("_")[1]
        if not (p / "segmentation.nii.gz").exists():
            raise FileNotFoundError(f"{p / 'segmentation.nii.gz'} tidak ada")
        jobs.append((cid, "kits23", cid, p / "imaging.nii.gz", p / "segmentation.nii.gz"))
    rcc_dir = Path(rcc_dir) if rcc_dir else None
    for i, p in enumerate(sorted((rcc_dir / "images").glob("*.nii.gz")) if rcc_dir else [], 1):
        seg = rcc_dir / "annotations" / (p.name[:-7] + "_seg.nii.gz")
        jobs.append((f"rccaid_{i:03d}", "rccaid", "", p, seg))  # patient_id RCC-AID tidak ada secara lokal
    tasks = [t for cid, _, _, img, seg in jobs
             for t in ((img, dest / "image" / f"{cid}.nii.gz"), (seg, dest / "segmentation" / f"{cid}.nii.gz"))]
    if workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for n, _ in enumerate(ex.map(_place_job, tasks, chunksize=1), 1):
                if n % 50 == 0 or n == len(tasks):
                    log(f"ditempatkan {n}/{len(tasks)} file")
    orients = iter(_place(*t) for t in tasks)  # sudah ada (paralel) -> hanya membaca header; workers=1 -> menempatkan
    rows = []
    for n, (cid, source, patient, img, seg) in enumerate(jobs, 1):
        orient, orient_seg = next(orients), next(orients)
        assert orient == orient_seg, f"{cid}: orientasi gambar {orient} != label {orient_seg}"
        h = nib.load(str(dest / "image" / f"{cid}.nii.gz")).header
        rows.append({"case_id": cid, "source": source, "patient_id": patient, "orig_image": f"{img.parent.name}/{img.name}",
                     "orig_segmentation": f"{seg.parent.name}/{seg.name}", "orient_orig": orient, "reoriented": int(orient != "".join(ORIENT)),
                     "shape": "x".join(map(str, h.get_data_shape())),
                     "spacing_mm": "x".join(f"{z:.3f}" for z in h.get_zooms()[:3])})
        if n % 50 == 0 or n == len(jobs):
            log(f"{n}/{len(jobs)} CT")
    with open(dest / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def compute_case_stats(dest=None, log=print):
    """dest/case_stats.csv: volume ginjal, tumor, kista (mL) per CT dari dest/segmentation (label 1/2/3)."""
    import nibabel as nib
    import numpy as np
    dest = Path(dest or config.DATASET)
    with open(dest / "manifest.csv", encoding="utf-8") as f:
        manifest = list(csv.DictReader(f))
    out = []
    for n, m in enumerate(manifest, 1):
        img = nib.load(str(dest / "segmentation" / f"{m['case_id']}.nii.gz"))
        a = np.asarray(img.dataobj)
        if np.count_nonzero(a > 3) or np.count_nonzero(a < 0):
            raise ValueError(f"{m['case_id']}: ada label di luar 0-3")
        ml = float(np.prod(img.header.get_zooms()[:3])) / 1000.0
        k, t, c = (np.count_nonzero(a == v) * ml for v in (1, 2, 3))
        out.append({"case_id": m["case_id"], "source": m["source"], "kidney_ml": round(k, 3),
                    "tumor_ml": round(t, 3), "cyst_ml": round(c, 3), "has_cyst": int(c > 0)})
        if n % 100 == 0 or n == len(manifest):
            log(f"{n}/{len(manifest)} CT")
    with open(dest / "case_stats.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out


def load_stats(dest=None):
    with open(Path(dest or config.DATASET) / "case_stats.csv", encoding="utf-8") as f:
        return {r["case_id"]: {"source": r["source"], "tumor_ml": float(r["tumor_ml"]),
                               "cyst_ml": float(r["cyst_ml"]), "has_cyst": int(r["has_cyst"])}
                for r in csv.DictReader(f)}


# ---------- split dan subset berlabel ----------

def make_split(ids, seed=config.SEED, sizes=None):
    """Split acak (seed tetap) menjadi train/val/test dengan ukuran persis."""
    sizes = sizes or config.SPLIT
    ids = sorted(ids)
    if len(ids) != sum(sizes.values()):
        raise ValueError(f"{len(ids)} CT, tetapi ukuran split berjumlah {sum(sizes.values())}")
    random.Random(seed).shuffle(ids)
    a, b = sizes["train"], sizes["train"] + sizes["val"]
    return {"train": sorted(ids[:a]), "val": sorted(ids[a:b]), "test": sorted(ids[b:])}


def _allocate(sizes, n):
    """Bagi n slot ke strata sebanding ukuran (sisa ke pecahan terbesar). Jumlah hasil = n."""
    total = sum(sizes.values())
    raw = {k: v * n / total for k, v in sizes.items()}
    alloc = {k: math.floor(x) for k, x in raw.items()}
    for k in sorted(raw, key=lambda k: (-(raw[k] - alloc[k]), k))[: n - sum(alloc.values())]:
        alloc[k] += 1
    return alloc


def pick_labeled(train_ids, stats, n=None, seed=config.SEED):
    """Pilih n CT berlabel dengan stratifikasi: ada/tidaknya kista x tercile volume tumor."""
    n = n or config.N_LABELED
    order = sorted(train_ids, key=lambda i: (stats[i]["tumor_ml"], i))
    tercile = {i: min(2, k * 3 // len(order)) for k, i in enumerate(order)}
    groups = defaultdict(list)
    for i in train_ids:
        groups[(stats[i]["has_cyst"], tercile[i])].append(i)
    alloc = _allocate({k: len(v) for k, v in groups.items()}, n)
    rng = random.Random(seed)
    labeled = []
    for k in sorted(groups):
        g = sorted(groups[k])
        rng.shuffle(g)
        labeled += g[: alloc[k]]
    labeled = sorted(labeled)
    return {"labeled": labeled, "unlabeled": sorted(set(train_ids) - set(labeled))}


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_splits(dest=None, splits_dir=None):
    """Tulis splits/split.json dan splits/labeled_25.json. Hanya KiTS23 (RCC-AID butuh patient_id untuk split per pasien)."""
    if set(config.SOURCES) != {"kits23"}:
        raise NotImplementedError("sumber selain kits23 butuh patient_id supaya split per pasien")
    stats = load_stats(dest)
    ids = [i for i, r in stats.items() if r["source"] in config.SOURCES]
    split = make_split(ids)
    lab = pick_labeled(split["train"], stats)
    d = Path(splits_dir or config.SPLITS)
    d.mkdir(parents=True, exist_ok=True)
    meta = {"seed": config.SEED, "sources": list(config.SOURCES)}
    (d / "split.json").write_text(json.dumps({**meta, **split}, indent=1), encoding="utf-8")
    (d / "labeled_25.json").write_text(json.dumps({**meta, **lab}, indent=1), encoding="utf-8")
    cyst = lambda xs: sum(stats[i]["has_cyst"] for i in xs)  # noqa: E731
    return {k: (len(v), cyst(v)) for k, v in {**split, **lab}.items()}  # (jumlah CT, yang berkista)


def load_splits(splits_dir=None, labels="25"):
    """(split, subset berlabel). labels="25" -> labeled_25.json (86 CT); "10" -> labeled_10.json (34 CT, nested)."""
    d = Path(splits_dir or config.SPLITS)
    return (json.loads((d / "split.json").read_text(encoding="utf-8")),
            json.loads((d / config.LABEL_FILES[labels]).read_text(encoding="utf-8")))


def write_labeled_10(dest=None, splits_dir=None, seed=config.SEED):
    """Tulis splits/labeled_10.json (seed 42) atau labeled_10_s<seed>.json: 34 CT dipilih DI DALAM 86 CT labeled_25
    (stratifikasi sama); unlabeled = 342 - 34 = 308. Tidak mengubah split.json / labeled_25.json. Menolak menimpa."""
    d = Path(splits_dir or config.SPLITS)
    out = d / config.LABEL_FILES["10" if seed == config.SEED else f"10_s{seed}"]
    if out.exists():
        raise FileExistsError(f"{out} sudah ada; tidak ditimpa")
    split, lab25 = load_splits(d)
    sub = pick_labeled(lab25["labeled"], load_stats(dest), n=config.N_LABELED_10, seed=seed)
    lab = {"labeled": sub["labeled"], "unlabeled": sorted(set(split["train"]) - set(sub["labeled"]))}
    assert set(lab["labeled"]) <= set(lab25["labeled"]) and len(lab["unlabeled"]) == len(split["train"]) - config.N_LABELED_10
    meta = {"seed": seed, "sources": list(config.SOURCES), "nested_in": config.LABEL_FILES["25"]}
    out.write_text(json.dumps({**meta, **lab}, indent=1), encoding="utf-8")
    return out


# ---------- dataset nnU-Net ----------

def members(key, split, lab, selected=None):
    """Anggota dataset nnU-Net: real = label asli; pseudo = label dari model; empty = tanpa label (mask kosong)."""
    real_all, val = split["train"], split["val"]
    key = re.sub(r"_s\d+$", "", key)  # varian seed: anggotanya ditentukan lab (labeled_10_s<seed>.json)
    key = {
        "10persen": "25persen",
        "pl_semua_10": "pl_semua",
        "pl_yakin_10": "pl_yakin",
        "plstab_10": "pl_yakin",
        "stpp_10": "pl_yakin",
        "pl_acak_10": "pl_yakin",
        "ssl_10": "ssl",
    }.get(key, key)
    if key == "100persen":
        return {"real": real_all, "pseudo": [], "empty": [], "val": val}
    if key == "25persen":
        return {"real": lab["labeled"], "pseudo": [], "empty": [], "val": val}
    if key == "pl_semua":
        return {"real": lab["labeled"], "pseudo": lab["unlabeled"], "empty": [], "val": val}
    if key == "pl_yakin":
        if selected is None:
            raise ValueError("dataset seleksi pseudo-label butuh daftar CT terpilih (selected)")
        return {"real": lab["labeled"], "pseudo": sorted(selected), "empty": [], "val": val}
    if key == "ssl":
        return {"real": lab["labeled"], "pseudo": [], "empty": lab["unlabeled"], "val": val}
    raise KeyError(key)


def build_nnunet_dataset(key, mem, pseudo_dir=None, raw=None, data=None):
    """Bangun nnUNet_raw/Dataset<ID>_<nama>/{imagesTr,labelsTr,dataset.json}. Mengembalikan isi splits_final.json."""
    import nibabel as nib
    import numpy as np
    data, raw = Path(data or config.DATASET), Path(raw or config.NNUNET_RAW)
    did, name = config.DATASETS[key]
    folder = raw / f"Dataset{did:03d}_{name}"
    if folder.exists():  # selalu dibangun ulang: pseudo-label lama atau CT yang tidak lagi terpilih tidak boleh tertinggal
        shutil.rmtree(folder)  # isinya hanya hardlink/salinan dari dataset/ dan pseudo_dir, mask kosong, dataset.json
    for cid in mem["real"] + mem["pseudo"] + mem["empty"] + mem["val"]:
        _link_or_copy(data / "image" / f"{cid}.nii.gz", folder / "imagesTr" / f"{cid}_0000.nii.gz")
        label = folder / "labelsTr" / f"{cid}.nii.gz"
        if cid in mem["real"] or cid in mem["val"]:
            _link_or_copy(data / "segmentation" / f"{cid}.nii.gz", label)
        elif cid in mem["pseudo"]:
            _link_or_copy(Path(pseudo_dir) / f"{cid}.nii.gz", label)
        else:  # tanpa label: mask kosong dengan geometri gambar
            ref = nib.load(str(data / "image" / f"{cid}.nii.gz"))
            label.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(np.zeros(ref.shape[:3], np.uint8), ref.affine), str(label))
    train = sorted(mem["real"] + mem["pseudo"] + mem["empty"])
    n_train = len(train) + len(mem["val"])
    (folder / "dataset.json").write_text(json.dumps({**DATASET_JSON, "numTraining": n_train}, indent=1), encoding="utf-8")
    return [{"train": train, "val": sorted(mem["val"])}]


def copy_dataset_json(key, raw=None, preprocessed=None):
    """Salin dataset.json dari nnUNet_raw ke nnUNet_preprocessed. Biasanya dilakukan perencana nnU-Net; untuk dataset
    yang plans-nya disalin (extract_fingerprint -> move_plans -> preprocess) harus dilakukan sendiri sebelum preprocess."""
    did, name = config.DATASETS[key]
    src = Path(raw or config.NNUNET_RAW) / f"Dataset{did:03d}_{name}" / "dataset.json"
    dst = Path(preprocessed or config.NNUNET_PREPROCESSED) / f"Dataset{did:03d}_{name}" / "dataset.json"
    if not dst.parent.is_dir():
        raise FileNotFoundError(f"{dst.parent} belum ada: jalankan nnUNetv2_extract_fingerprint dulu")
    shutil.copy2(src, dst)
    return dst


def write_splits_final(key, folds, preprocessed=None):
    """Tulis splits_final.json ke nnUNet_preprocessed/Dataset<ID>_<nama> (folder dibuat oleh nnUNetv2_extract_fingerprint)."""
    did, name = config.DATASETS[key]
    folder = Path(preprocessed or config.NNUNET_PREPROCESSED) / f"Dataset{did:03d}_{name}"
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} belum ada: jalankan nnUNetv2_extract_fingerprint atau plan_and_preprocess dulu")
    (folder / "splits_final.json").write_text(json.dumps(folds, indent=1), encoding="utf-8")
    return folder / "splits_final.json"


def build_pred_inputs(split, lab=None, raw=None, data=None, include_test=False, include_unlabeled=False):
    """nnUNet_raw/_pred_inputs/{val[,unlabeled][,test]}/<id>_0000.nii.gz untuk nnUNetv2_predict (hardlink).

    Secara default HANYA membangun `val` agar 74 CT holdout uji tetap terisolasi dari alur setup rutin.
    Tambahkan `include_unlabeled=True` bila perlu folder `unlabeled`, dan `include_test=True` (CLI: `--include-test`)
    HANYA saat evaluasi akhir.
    """
    data, raw = Path(data or config.DATASET), Path(raw or config.NNUNET_RAW)
    parts = {"val": split["val"]}
    if include_unlabeled:
        if lab is None:
            raise ValueError("include_unlabeled=True memerlukan argumen lab")
        parts["unlabeled"] = lab["unlabeled"]
    if include_test:
        parts["test"] = split["test"]
    for part, ids in parts.items():
        for cid in ids:
            _link_or_copy(data / "image" / f"{cid}.nii.gz", raw / "_pred_inputs" / part / f"{cid}_0000.nii.gz")
    return {p: raw / "_pred_inputs" / p for p in parts}


# ---------- uji mandiri ----------

def _demo():
    import tempfile
    import nibabel as nib
    import numpy as np
    from nibabel import orientations as o

    def make(path, axcodes, seed, label=False):
        rng = np.random.default_rng(seed)
        a = (rng.integers(0, 4, (6, 7, 8)) if label else rng.integers(-100, 300, (6, 7, 8))).astype(np.uint8 if label else np.int16)
        ras = nib.Nifti1Image(a, np.diag([1.0, 1.0, 2.0, 1.0]))
        t = o.ornt_transform(o.axcodes2ornt(("R", "A", "S")), o.axcodes2ornt(axcodes))
        nib.save(ras.as_reoriented(t), str(path))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        arch = tmp / "archived"
        kits = tmp / "kits23" / "dataset"   # bentuk asli KiTS23: case_XXXXX/{imaging,segmentation}.nii.gz
        for d in ("RCC-AID/images", "RCC-AID/annotations"):
            (arch / d).mkdir(parents=True)
        for i in range(12):
            (kits / f"case_{i:05d}").mkdir(parents=True)
            make(kits / f"case_{i:05d}" / "imaging.nii.gz", ORIENT, i)
            make(kits / f"case_{i:05d}" / "segmentation.nii.gz", ORIENT, 100 + i, label=True)
        for i, ax in enumerate((("L", "P", "S"), ("R", "A", "S"))):
            make(arch / "RCC-AID/images" / f"KICH_x{i}.nii.gz", ax, 50 + i)
            make(arch / "RCC-AID/annotations" / f"KICH_x{i}_seg.nii.gz", ax, 150 + i, label=True)
        ds = tmp / "dataset"
        try:
            build_dataset_folder(tmp / "tidak_ada", ds, log=lambda *_: None)
        except FileNotFoundError:
            pass
        else:
            raise SystemExit("path KiTS23 salah harus ditolak dengan pesan jelas")
        only_kits = build_dataset_folder(kits, tmp / "dataset_kits", log=lambda *_: None)  # tanpa RCC-AID (kasus umum)
        assert len(only_kits) == 12 and {r["source"] for r in only_kits} == {"kits23"}
        rows = build_dataset_folder(kits, ds, log=lambda *_: None, rcc_dir=arch / "RCC-AID")
        assert len(rows) == 14 and [r["reoriented"] for r in rows].count(1) == 2  # hanya dua CT RCC-AID (LPS, RAS) direorientasi
        for r in rows:
            img = nib.load(str(ds / "image" / f"{r['case_id']}.nii.gz"))
            assert "".join(nib.aff2axcodes(img.affine)) == "IPL", r
        # isi piksel sama di ruang dunia
        orig = nib.as_closest_canonical(nib.load(str(arch / "RCC-AID/images/KICH_x0.nii.gz"))).get_fdata()
        new = nib.as_closest_canonical(nib.load(str(ds / "image/rccaid_001.nii.gz"))).get_fdata()
        assert np.array_equal(orig, new)
        stats = compute_case_stats(ds, log=lambda *_: None)
        assert len(stats) == 14 and all(s["tumor_ml"] >= 0 for s in stats)
        st = load_stats(ds)
        kits = sorted(i for i, r in st.items() if r["source"] == "kits23")
        split = make_split(kits, seed=1, sizes={"train": 8, "val": 2, "test": 2})
        assert sorted(split["train"] + split["val"] + split["test"]) == kits and len(split["train"]) == 8
        assert split == make_split(kits, seed=1, sizes={"train": 8, "val": 2, "test": 2})  # deterministik
        lab = pick_labeled(split["train"], st, n=3, seed=1)
        assert len(lab["labeled"]) == 3 and len(lab["unlabeled"]) == 5
        assert sum(_allocate({"a": 5, "b": 3, "c": 1}, 4).values()) == 4
        raw = tmp / "raw"
        pse = tmp / "pse"
        pse.mkdir()
        mem = members("pl_yakin", split, lab, selected=lab["unlabeled"][:2])
        for cid in mem["pseudo"]:
            _link_or_copy(ds / "segmentation" / f"{cid}.nii.gz", pse / f"{cid}.nii.gz")
        folds = build_nnunet_dataset("pl_yakin", mem, pse, raw, ds)
        did, name = config.DATASETS["pl_yakin"]
        f = raw / f"Dataset{did:03d}_{name}"
        assert len(list((f / "imagesTr").iterdir())) == len(list((f / "labelsTr").iterdir())) == 3 + 2 + 2
        assert json.loads((f / "dataset.json").read_text())["numTraining"] == 7
        assert folds[0]["val"] == split["val"] and len(folds[0]["train"]) == 5
        # seleksi berubah -> dibangun ulang: CT yang tidak lagi terpilih tidak tertinggal
        mem1 = members("pl_yakin", split, lab, selected=lab["unlabeled"][:1])
        build_nnunet_dataset("pl_yakin", mem1, pse, raw, ds)
        assert len(list((f / "labelsTr").iterdir())) == 3 + 1 + 2
        assert (ds / "segmentation" / f"{split['val'][0]}.nii.gz").exists()  # sumber hardlink tetap ada
        memssl = members("ssl", split, lab)
        build_nnunet_dataset("ssl", memssl, None, raw, ds)
        did, name = config.DATASETS["ssl"]
        empty = nib.load(str(raw / f"Dataset{did:03d}_{name}" / "labelsTr" / f"{lab['unlabeled'][0]}.nii.gz")).get_fdata()
        assert empty.sum() == 0
        pre = tmp / "pre"
        (pre / f"Dataset{did:03d}_{name}").mkdir(parents=True)
        assert write_splits_final("ssl", folds, pre).exists()
        # Isolasi data uji: build_pred_inputs() secara default HANYA membangun val (tidak menyentuh test!)
        p_def = build_pred_inputs(split, lab, raw, ds)
        assert set(p_def) == {"val"} and len(list(p_def["val"].iterdir())) == 2
        assert not (raw / "_pred_inputs" / "test").exists()
        assert not (raw / "_pred_inputs" / "unlabeled").exists()
        p_unl = build_pred_inputs(split, lab, raw, ds, include_unlabeled=True)
        assert set(p_unl) == {"val", "unlabeled"} and len(list(p_unl["unlabeled"].iterdir())) == 5
        assert not (raw / "_pred_inputs" / "test").exists()
        p_test = build_pred_inputs(split, lab, raw, ds, include_test=True)
        assert "test" in p_test and len(list(p_test["test"].iterdir())) == 2
    print("data OK")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "build":
        build_dataset_folder(workers=int(sys.argv[2]) if len(sys.argv) > 2 else 1, rcc_dir=config.RCCAID_DIR)
    elif cmd == "stats":
        compute_case_stats()
    elif cmd == "split":
        print(write_splits())
    elif cmd == "pred-inputs":
        import argparse
        ap = argparse.ArgumentParser()
        ap.add_argument("cmd")
        ap.add_argument("--labels", default="10", choices=list(config.LABEL_FILES))
        ap.add_argument("--include-unlabeled", action="store_true")
        ap.add_argument("--include-test", action="store_true",
                        help="HANYA untuk evaluasi akhir: buka 74 CT holdout test ke _pred_inputs/test")
        a = ap.parse_args()
        sp, lb = load_splits(labels=a.labels)
        print(build_pred_inputs(sp, lb, include_test=a.include_test, include_unlabeled=a.include_unlabeled))
    else:
        _demo()
