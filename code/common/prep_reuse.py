"""Preprocess dataset turunan dengan memakai ulang preprocessed dataset sumber (config.PREP_REUSE_SOURCE, Dataset501).

Pengganti nnUNetv2_preprocess untuk dataset yang semua CT-nya juga ada di sumber dengan plans yang sama (selain
dataset_name). Per kasus di nnUNet_raw/<target>:
  gt     : imagesTr dan labelsTr samefile dengan raw sumber -> hardlink <case>.b2nd, <case>_seg.b2nd, <case>.pkl
  pseudo : hanya imagesTr samefile (label = pseudo-label)  -> hardlink <case>.b2nd; label dibuat ulang lewat
           DefaultPreprocessor.run_case milik nnU-Net (baca, transpose, crop_to_nonzero, resample seg,
           class_locations, modify_seg_fn, cast) dengan normalisasi dan resample GAMBAR dilewati;
           bbox, shape, dan properti lain harus sama dengan pkl sumber; pkl = pkl sumber + class_locations baru;
           _seg.b2nd ditulis oleh nnUNetDatasetBlosc2.save_case (parameter blosc2 sama dengan run_case_save)
  lainnya: galat (tidak pernah diam-diam preprocess penuh)
Lalu gt_segmentations/<case>.nii.gz = hardlink labelsTr target (seperti nnUNetv2_preprocess).

Anti-cache basi:
- Sebelum `_run`, memeriksa `samefile` `gt_segmentations/` dan memverifikasi manifest checksum
  (`_prep_reuse_manifest.json`: sha256, ukuran, mtime, path, dan kind sumber label setiap kasus).
- Jika `labelsTr` berubah (mis. pseudo-label dari S-10 baru menggantikan S-10 lama) atau manifest belum ada/tidak cocok,
  cache lama kasus tersebut dihapus secara eksplisit sebelum `_run` sehingga WAJIB di-preprocess ulang (tidak pernah
  diam-diam dilewati). Kasus yatim (tidak lagi terpilih) juga dibersihkan.

Uji mandiri (nnU-Net asli, data sintetis):
    python -m common.prep_reuse
"""
import hashlib
import json
import multiprocessing
import os
import shutil
from pathlib import Path

import numpy as np

from . import config

_TMP = ".__reuse_tmp"
_MANIFEST = "_prep_reuse_manifest.json"


def _plans(pre_ds):
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    pm = PlansManager(str(pre_ds / f"{config.PLANS}.json"))
    return pm, pm.get_configuration(config.NNUNET_CONFIG), load_json(str(pre_ds / "dataset.json"))


def check_plans(src_pre, dst_pre):
    """Plans sumber dan target harus identik selain dataset_name."""
    a, b = (json.loads((d / f"{config.PLANS}.json").read_text(encoding="utf-8")) for d in (src_pre, dst_pre))
    a.pop("dataset_name"), b.pop("dataset_name")
    if a != b:
        raise SystemExit(f"plans {src_pre.name} dan {dst_pre.name} berbeda (selain dataset_name); tidak bisa dipakai ulang")


def cases(raw_ds):
    from batchgenerators.utilities.file_and_folder_operations import load_json
    from nnunetv2.utilities.utils import get_filenames_of_train_images_and_targets
    return get_filenames_of_train_images_and_targets(str(raw_ds), load_json(str(raw_ds / "dataset.json")))


def kind_of(case, files, src_cases):
    """gt | pseudo; galat bila gambar tidak sama dengan sumber."""
    s = src_cases.get(case)
    if s is None or len(s["images"]) != len(files["images"]) or \
            not all(os.path.samefile(a, b) for a, b in zip(files["images"], s["images"])):
        raise RuntimeError(f"{case}: gambar raw tidak samefile dengan dataset sumber; pakai nnUNetv2_preprocess penuh")
    return "gt" if os.path.samefile(files["label"], s["label"]) else "pseudo"


def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _label_fingerprint(label_path, kind):
    p = Path(label_path)
    st = p.stat()
    return {
        "kind": kind,
        "sha256": _file_sha256(p),
        "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns),
        "path": str(p.resolve()),
    }


def _load_manifest(dst_pre):
    p = Path(dst_pre) / _MANIFEST
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        return data.get("cases", {}) if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _save_manifest(dst_pre, src_name, cases_fp):
    p = Path(dst_pre) / _MANIFEST
    tmp = p.with_name(_MANIFEST + ".tmp")
    payload = {"source": src_name, "cases": cases_fp}
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True), encoding="utf-8")
    os.replace(tmp, p)


def same(a, b):
    """Kesamaan rekursif untuk isi pkl nnU-Net (dict, list, tuple, numpy)."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    return a == b


class _NoImageResample:
    """ConfigurationManager yang resample gambarnya diganti placeholder kosong (gambar sudah ada di sumber)."""

    def __init__(self, cm):
        self._cm, self.new_shape = cm, None

    def __getattr__(self, k):
        return getattr(self._cm, k)

    def resampling_fn_data(self, data, new_shape, *args, **kwargs):
        self.new_shape = tuple(int(i) for i in new_shape)
        return np.empty((data.shape[0], 0, 0, 0), np.float32)


def label_only(files, pm, cm, dataset_json):
    """(seg int16, properti) persis seperti DefaultPreprocessor.run_case_save, tanpa normalisasi/resample gambar."""
    class LabelOnly(cm.preprocessor_class):
        def _normalize(self, data, *args, **kwargs):  # tidak memengaruhi seg; hasil gambar dibuang
            return data

    cmx = _NoImageResample(cm)
    _, seg, props = LabelOnly(verbose=False).run_case(files["images"], files["label"], pm, cmx, dataset_json)
    return seg.astype(np.int16, copy=False), props, cmx.new_shape   # cast int16 = run_case_save


def _link(src, dst):
    if dst.exists():
        if not os.path.samefile(src, dst):
            raise RuntimeError(f"{dst} sudah ada dan bukan hardlink {src}; tidak ditimpa (hapus manual bila perlu)")
        return
    os.link(src, dst)


def write_label(seg, props, out, cm):
    """Tulis <out>_seg.b2nd dan <out>.pkl (pkl terakhir = tanda kasus lengkap) lewat save_case nnU-Net."""
    from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDatasetBlosc2, comp_blosc2_params
    blocks_seg, chunks_seg = comp_blosc2_params(seg.shape, tuple(cm.patch_size), seg.itemsize)
    tmp = str(out) + _TMP
    for f in (tmp + ".b2nd", tmp + "_seg.b2nd", tmp + ".pkl"):  # sisa run terputus
        Path(f).unlink(missing_ok=True)
    nnUNetDatasetBlosc2.save_case(np.zeros((1, 1, 1, 1), np.float32), seg, props, tmp, chunks=(1, 1, 1, 1),
                                  blocks=(1, 1, 1, 1), chunks_seg=chunks_seg, blocks_seg=blocks_seg)
    os.remove(tmp + ".b2nd")  # gambar dummy; gambar asli = hardlink sumber
    for suffix in ("_seg.b2nd", ".pkl"):
        os.link(tmp + suffix, str(out) + suffix)  # os.link gagal bila tujuan ada: tidak pernah menimpa
        os.remove(tmp + suffix)


def make_pseudo(files, src_trunc, out_trunc, pm, cm, dataset_json):
    """Label pseudo-label baru + pkl; dicek terhadap sumber. Mengembalikan pkl."""
    import blosc2
    from batchgenerators.utilities.file_and_folder_operations import load_pickle
    seg, props, new_shape = label_only(files, pm, cm, dataset_json)
    ref = load_pickle(str(src_trunc) + ".pkl")
    img_shape = tuple(blosc2.open(urlpath=str(src_trunc) + ".b2nd", mode="r").shape[1:])
    assert same(props["bbox_used_for_cropping"], ref["bbox_used_for_cropping"]), (out_trunc, "bbox")
    assert new_shape == img_shape == tuple(seg.shape[1:]), (out_trunc, new_shape, img_shape, seg.shape)
    diff = [k for k in set(props) | set(ref) if k != "class_locations" and not same(props.get(k), ref.get(k))]
    assert not diff, (out_trunc, "properti berbeda dari sumber", diff)
    pkl = {**ref, "class_locations": props["class_locations"]}
    write_label(seg, pkl, out_trunc, cm)
    return pkl


# ---------- pekerja (proses terpisah) ----------

_W = {}


def _init(src_pre, dst_pre):
    pm, cm, dj = _plans(Path(dst_pre))
    _W.update(pm=pm, cm=cm, dj=dj, src=Path(src_pre) / cm.data_identifier, dst=Path(dst_pre) / cm.data_identifier)


def _do_case(job):
    case, files, kind = job
    src, out = _W["src"] / case, _W["dst"] / case
    have = [Path(str(out) + s).exists() for s in (".b2nd", "_seg.b2nd", ".pkl")]
    if all(have):
        return case, "lewati"
    if kind == "gt":
        for s in (".b2nd", "_seg.b2nd", ".pkl"):  # pkl terakhir
            _link(Path(str(src) + s), Path(str(out) + s))
        return case, "gt"
    if have[1] or have[2]:
        raise RuntimeError(f"{out}: label/pkl setengah jadi tanpa pasangan; hapus manual lalu ulangi")
    _link(Path(str(src) + ".b2nd"), Path(str(out) + ".b2nd"))
    make_pseudo(files, src, out, _W["pm"], _W["cm"], _W["dj"])
    return case, "pseudo"


def _run(jobs, n_proc, src_pre, dst_pre, fn):
    if n_proc <= 1:
        _init(src_pre, dst_pre)
        return [fn(j) for j in jobs]
    with multiprocessing.get_context("spawn").Pool(n_proc, _init, (str(src_pre), str(dst_pre))) as p:
        return p.map(fn, jobs, chunksize=1)


def _purge_case(dst_data_dir, gt_dir, case, file_ending, src_data_dir=None):
    """Hapus cache preprocessed & gt_segmentation basi untuk satu kasus."""
    for s in ("_seg.b2nd", ".pkl"):
        Path(str(dst_data_dir / case) + s).unlink(missing_ok=True)
    img_b2 = Path(str(dst_data_dir / case) + ".b2nd")
    if img_b2.exists():
        if src_data_dir is None or not os.path.samefile(Path(str(src_data_dir / case) + ".b2nd"), img_b2):
            img_b2.unlink(missing_ok=True)
    (gt_dir / f"{case}{file_ending}").unlink(missing_ok=True)


def preprocess(src_name, dst_name, raw=None, pre=None, n_proc=2, log=print):
    """Isi nnUNet_preprocessed/<dst_name>/<data_identifier>/ dan gt_segmentations/ dengan memakai ulang src_name.

    Memeriksa checksum manifest dan samefile `gt_segmentations` SEBELUM `_run`: setiap kasus yang sumber labelnya
    berubah (atau cache lama tanpa manifest) dibersihkan dan di-preprocess ulang.
    """
    raw, pre = Path(raw or config.NNUNET_RAW), Path(pre or config.NNUNET_PREPROCESSED)
    src_pre, dst_pre = pre / src_name, pre / dst_name
    check_plans(src_pre, dst_pre)
    _, cm, dj = _plans(dst_pre)
    src_cases, dst_cases = cases(raw / src_name), cases(raw / dst_name)
    jobs = [(c, f, kind_of(c, f, src_cases)) for c, f in sorted(dst_cases.items())]  # semua dicek sebelum menulis

    src_data_dir = src_pre / cm.data_identifier
    dst_data_dir = dst_pre / cm.data_identifier
    gt_dir = dst_pre / "gt_segmentations"
    dst_data_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(exist_ok=True)

    ending = dj["file_ending"]
    valid_cases = set(dst_cases.keys())

    # 1. Bersihkan kasus yatim (tidak lagi ada di raw target, mis. seleksi berubah)
    for p in list(dst_data_dir.iterdir()):
        name = p.name
        if name.endswith("_seg.b2nd"):
            cid = name[:-9]
        elif name.endswith(".b2nd"):
            cid = name[:-5]
        elif name.endswith(".pkl"):
            cid = name[:-4]
        else:
            continue
        if cid not in valid_cases and _TMP not in cid:
            p.unlink(missing_ok=True)
    for p in list(gt_dir.iterdir()):
        if p.name.endswith(ending):
            cid = p.name[:-len(ending)]
            if cid not in valid_cases:
                p.unlink(missing_ok=True)

    # 2. Cek samefile gt_segmentations & manifest checksum SEBELUM _run (anti-cache basi)
    old_manifest = _load_manifest(dst_pre)
    new_manifest = {}
    stale_count = 0
    for c, f, kind in jobs:
        fp = _label_fingerprint(f["label"], kind)
        new_manifest[c] = fp
        out_files = [Path(str(dst_data_dir / c) + s) for s in (".b2nd", "_seg.b2nd", ".pkl")]
        any_pre = any(p.exists() for p in out_files)
        all_pre = all(p.exists() for p in out_files)
        gt_seg = gt_dir / f"{c}{ending}"

        old_fp = old_manifest.get(c)
        manifest_ok = (
            isinstance(old_fp, dict)
            and old_fp.get("kind") == kind
            and old_fp.get("sha256") == fp["sha256"]
            and old_fp.get("size") == fp["size"]
        )
        gt_samefile_ok = (not gt_seg.exists()) or os.path.samefile(f["label"], gt_seg)
        img_samefile_ok = (not out_files[0].exists()) or os.path.samefile(
            Path(str(src_data_dir / c) + ".b2nd"), out_files[0]
        )
        gt_seg_b2_ok = True
        if kind == "gt" and all_pre:
            gt_seg_b2_ok = all(
                os.path.samefile(Path(str(src_data_dir / c) + s), Path(str(dst_data_dir / c) + s))
                for s in (".b2nd", "_seg.b2nd", ".pkl")
            )

        if all_pre and manifest_ok and gt_samefile_ok and img_samefile_ok and gt_seg_b2_ok:
            continue

        if any_pre or gt_seg.exists():
            stale_count += 1
            _purge_case(dst_data_dir, gt_dir, c, ending, src_data_dir=src_data_dir)

    done = _run(jobs, n_proc, src_pre, dst_pre, _do_case)
    for c, f in dst_cases.items():
        _link(Path(f["label"]), gt_dir / f"{c}{ending}")
    _save_manifest(dst_pre, src_name, new_manifest)
    n = {k: sum(1 for _, s in done if s == k) for k in ("gt", "pseudo", "lewati")}
    extra = f" (cache basi dibersihkan: {stale_count})" if stale_count else ""
    log(f"{dst_name}: {len(jobs)} kasus dari {src_name}: {n}{extra}")
    return n


# ---------- validasi terhadap dataset lama hasil nnUNetv2_preprocess ----------

def _b2(path):
    import blosc2
    return blosc2.open(urlpath=str(path), mode="r")[:]


def _verify_case(job):
    """Bandingkan hasil logika reuse dengan file dataset lama (dibuat nnUNetv2_preprocess). Mengembalikan (kasus, jenis, beda)."""
    from batchgenerators.utilities.file_and_folder_operations import load_pickle
    case, files, kind = job
    src, old = _W["src"] / case, _W["dst"] / case   # _W["dst"] = dataset lama
    if kind == "gt":
        same_inode = all(os.path.samefile(str(src) + s, str(old) + s) for s in (".b2nd", "_seg.b2nd", ".pkl"))
        if same_inode:
            return case, kind, []
        diff = [s for s in (".b2nd", "_seg.b2nd") if not np.array_equal(_b2(str(src) + s), _b2(str(old) + s))]
        if not same(load_pickle(str(src) + ".pkl"), load_pickle(str(old) + ".pkl")):
            diff.append(".pkl")
        return case, kind, diff
    tmp = _W["tmp"] / case
    for s in (".b2nd", "_seg.b2nd", ".pkl"):
        Path(str(tmp) + s).unlink(missing_ok=True)
    try:
        pkl = make_pseudo(files, src, tmp, _W["pm"], _W["cm"], _W["dj"])
    except AssertionError as e:
        return case, kind, [f"assert: {e}"]
    ref, diff = load_pickle(str(old) + ".pkl"), []
    if not np.array_equal(_b2(str(tmp) + "_seg.b2nd"), _b2(str(old) + "_seg.b2nd")):
        diff.append("seg")
    cl, cr = pkl["class_locations"], ref["class_locations"]
    if cl.keys() != cr.keys():
        diff.append(f"class_locations kunci {list(cl)} vs {list(cr)}")
    else:
        diff += [f"class_locations {k}" for k in cl if not np.array_equal(np.asarray(cl[k]), np.asarray(cr[k]))]
    diff += [f"pkl {k}" for k in set(pkl) | set(ref) if k != "class_locations" and not same(pkl.get(k), ref.get(k))]
    if not np.array_equal(_b2(str(src) + ".b2nd"), _b2(str(old) + ".b2nd")):
        diff.append("gambar sumber != gambar lama")
    return case, kind, diff


def _init_verify(src_pre, old_pre, tmp):
    _init(src_pre, old_pre)
    _W["tmp"] = Path(tmp)


def verify(src_name, old_name, raw=None, pre=None, n_proc=2, log=print):
    """Jalankan logika reuse untuk dataset lama (sudah di-preprocess penuh) ke folder sementara dan bandingkan."""
    raw, pre = Path(raw or config.NNUNET_RAW), Path(pre or config.NNUNET_PREPROCESSED)
    check_plans(pre / src_name, pre / old_name)
    src_cases = cases(raw / src_name)
    jobs = [(c, f, kind_of(c, f, src_cases)) for c, f in sorted(cases(raw / old_name).items())]
    tmp = pre / old_name / "_verify_reuse"
    tmp.mkdir(exist_ok=True)
    args = (str(pre / src_name), str(pre / old_name), str(tmp))
    if n_proc <= 1:
        _init_verify(*args)
        res = [_verify_case(j) for j in jobs]
    else:
        with multiprocessing.get_context("spawn").Pool(n_proc, _init_verify, args) as p:
            res = p.map(_verify_case, jobs, chunksize=1)
    report = {}
    for kind in ("gt", "pseudo"):
        r = [x for x in res if x[1] == kind]
        report[kind] = {"n": len(r), "lolos": sum(1 for x in r if not x[2]), "gagal": {c: d for c, _, d in r if d}}
    ok = all(not v["gagal"] for v in report.values())
    if ok:
        shutil.rmtree(tmp)
    log(f"verifikasi {old_name} vs reuse dari {src_name}: " + ", ".join(
        f"{k}: {v['lolos']}/{v['n']} lolos" for k, v in report.items()) + ("" if ok else f"; GAGAL: {report}"))
    return ok, report


# ---------- uji mandiri: data sintetis, preprocess nnU-Net asli sebagai pembanding ----------

def _demo():
    import tempfile
    import SimpleITK as sitk
    from batchgenerators.utilities.file_and_folder_operations import load_pickle
    from nnunetv2.preprocessing.preprocessors.default_preprocessor import DefaultPreprocessor
    from .data import DATASET_JSON

    plans = {"dataset_name": "X", "plans_name": config.PLANS, "original_median_spacing_after_transp": [2.0, 1.0, 1.0],
             "original_median_shape_after_transp": [12, 20, 22], "image_reader_writer": "SimpleITKIO",
             "transpose_forward": [0, 2, 1], "transpose_backward": [0, 2, 1], "label_manager": "LabelManager",
             "experiment_planner_used": "ExperimentPlanner",
             "foreground_intensity_properties_per_channel": {"0": {"mean": 50.0, "std": 30.0, "percentile_00_5": -50.0,
                                                                   "percentile_99_5": 200.0, "max": 300.0, "min": -100.0,
                                                                   "median": 50.0}},
             "configurations": {config.NNUNET_CONFIG: {
                 "data_identifier": f"{config.PLANS}_{config.NNUNET_CONFIG}", "preprocessor_name": "DefaultPreprocessor",
                 "batch_size": 2, "patch_size": [8, 8, 8], "median_image_size_in_voxels": [15, 26, 30],
                 "spacing": [1.6, 0.8, 0.75], "normalization_schemes": ["CTNormalization"], "use_mask_for_norm": [False],
                 "resampling_fn_data": "resample_data_or_seg_to_shape", "resampling_fn_seg": "resample_data_or_seg_to_shape",
                 "resampling_fn_data_kwargs": {"is_seg": False, "order": 3, "order_z": 0, "force_separate_z": None},
                 "resampling_fn_seg_kwargs": {"is_seg": True, "order": 1, "order_z": 0, "force_separate_z": None},
                 "resampling_fn_probabilities": "resample_data_or_seg_to_shape",
                 "resampling_fn_probabilities_kwargs": {"is_seg": False, "order": 1, "order_z": 0, "force_separate_z": None},
                 "architecture": {"network_class_name": "x", "arch_kwargs": {}, "_kw_requires_import": []},
                 "batch_dice": True}}}
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        raw, pre, img_dir = tmp / "raw", tmp / "pre", tmp / "img"
        img_dir.mkdir()
        names = {"src": "Dataset901_Src", "old": "Dataset902_Old", "new": "Dataset903_New"}
        for n in names.values():
            for d in (raw / n / "imagesTr", raw / n / "labelsTr", pre / n):
                d.mkdir(parents=True)
            (raw / n / "dataset.json").write_text(json.dumps({**DATASET_JSON, "numTraining": 3}))
            (pre / n / "dataset.json").write_text(json.dumps({**DATASET_JSON, "numTraining": 3}))
            (pre / n / f"{config.PLANS}.json").write_text(json.dumps({**plans, "dataset_name": n}))

        def nii(a, path):
            im = sitk.GetImageFromArray(a)
            im.SetSpacing((0.9, 1.1, 2.0))
            sitk.WriteImage(im, str(path))

        for i, c in enumerate(("c0", "c1", "c2")):
            img = rng.integers(-100, 300, (12, 20, 22)).astype(np.int16)
            img[:, :3] = 0          # tepi nol -> crop_to_nonzero memotong dan menulis -1 di seg
            img[:2] = 0
            gt = np.zeros(img.shape, np.uint8)
            gt[3:9, 5:15, 4:18] = 1
            gt[4:8, 7:12, 6:12] = 2
            gt[5:7, 12:14, 13:16] = 3
            pseudo = np.roll(gt, i + 1, axis=2)
            nii(img, img_dir / f"{c}.nii.gz")
            nii(gt, img_dir / f"{c}_gt.nii.gz")
            nii(pseudo, img_dir / f"{c}_ps.nii.gz")
            for n in names.values():
                os.link(img_dir / f"{c}.nii.gz", raw / n / "imagesTr" / f"{c}_0000.nii.gz")
            os.link(img_dir / f"{c}_gt.nii.gz", raw / names["src"] / "labelsTr" / f"{c}.nii.gz")
            lab = img_dir / (f"{c}_gt.nii.gz" if c == "c0" else f"{c}_ps.nii.gz")  # c0 = GT, c1/c2 = pseudo
            for n in (names["old"], names["new"]):
                os.link(lab, raw / n / "labelsTr" / f"{c}.nii.gz")
        # sumber dan "dataset lama" dibuat oleh preprocess nnU-Net asli
        for key in ("src", "old"):
            pm, cm, dj = _plans(pre / names[key])
            out = pre / names[key] / cm.data_identifier
            out.mkdir()
            for c, f in cases(raw / names[key]).items():
                DefaultPreprocessor(verbose=False).run_case_save(str(out / c), f["images"], f["label"], pm, cm, dj)
        n = preprocess(names["src"], names["new"], raw, pre, n_proc=2, log=lambda *_: None)  # jalur multiproses
        assert n == {"gt": 1, "pseudo": 2, "lewati": 0}, n
        assert (pre / names["new"] / _MANIFEST).is_file()
        assert preprocess(names["src"], names["new"], raw, pre, n_proc=1, log=lambda *_: None)["lewati"] == 3  # lanjut
        d_new, d_old, d_src = (pre / names[k] / cm.data_identifier for k in ("new", "old", "src"))
        assert os.path.samefile(d_new / "c0_seg.b2nd", d_src / "c0_seg.b2nd")
        for c in ("c0", "c1", "c2"):
            assert os.path.samefile(d_new / f"{c}.b2nd", d_src / f"{c}.b2nd")
            assert np.array_equal(_b2(d_new / f"{c}_seg.b2nd"), _b2(d_old / f"{c}_seg.b2nd")), c
            a, b = load_pickle(str(d_new / f"{c}.pkl")), load_pickle(str(d_old / f"{c}.pkl"))
            assert same(a, b), c
            assert (pre / names["new"] / "gt_segmentations" / f"{c}.nii.gz").exists()
        assert (_b2(d_new / "c1_seg.b2nd") == -1).any() and not np.array_equal(
            _b2(d_new / "c1_seg.b2nd"), _b2(d_src / "c1_seg.b2nd"))   # uji tidak sepele
        assert not list(d_new.glob(f"*{_TMP}*"))

        # Uji anti-cache basi 1: pseudo-label c1 berubah (simulasi S-10 baru menggantikan S-10 lama)
        old_c1_seg = _b2(d_new / "c1_seg.b2nd").copy()
        new_c1_label = img_dir / "c1_ps_v2.nii.gz"
        c1_arr = sitk.GetArrayFromImage(sitk.ReadImage(str(img_dir / "c1_ps.nii.gz")))
        c1_arr_v2 = np.roll(c1_arr, 2, axis=1)
        nii(c1_arr_v2, new_c1_label)
        (raw / names["new"] / "labelsTr" / "c1.nii.gz").unlink()
        os.link(new_c1_label, raw / names["new"] / "labelsTr" / "c1.nii.gz")
        n_stale = preprocess(names["src"], names["new"], raw, pre, n_proc=1, log=lambda *_: None)
        assert n_stale == {"gt": 0, "pseudo": 1, "lewati": 2}, n_stale
        assert not np.array_equal(_b2(d_new / "c1_seg.b2nd"), old_c1_seg), "c1_seg.b2nd harus berubah setelah labelsTr berubah"
        assert os.path.samefile(raw / names["new"] / "labelsTr" / "c1.nii.gz",
                                pre / names["new"] / "gt_segmentations" / "c1.nii.gz")

        # Uji anti-cache basi 2: manifest dihapus (cache lama tak terverifikasi tidak boleh diam-diam dilewati)
        (pre / names["new"] / _MANIFEST).unlink()
        n_noman = preprocess(names["src"], names["new"], raw, pre, n_proc=1, log=lambda *_: None)
        assert n_noman == {"gt": 1, "pseudo": 2, "lewati": 0}, n_noman

        ok, rep = verify(names["src"], names["old"], raw, pre, n_proc=2, log=lambda *_: None)
        assert ok and rep["gt"]["lolos"] == 1 and rep["pseudo"]["lolos"] == 2, rep
        # pembanding yang sengaja salah harus gagal
        (d_old / "c1_seg.b2nd").unlink()
        import blosc2
        blosc2.asarray(np.zeros_like(_b2(d_new / "c1_seg.b2nd")), urlpath=str(d_old / "c1_seg.b2nd"))
        ok, rep = verify(names["src"], names["old"], raw, pre, n_proc=1, log=lambda *_: None)
        assert not ok and "seg" in rep["pseudo"]["gagal"]["c1"], rep
        # gambar tidak samefile -> galat
        bad = raw / names["new"] / "imagesTr" / "c2_0000.nii.gz"
        bad.unlink()
        shutil.copy(img_dir / "c2.nii.gz", bad)
        try:
            preprocess(names["src"], names["new"], raw, pre, n_proc=1, log=lambda *_: None)
        except RuntimeError:
            pass
        else:
            raise AssertionError("gambar bukan hardlink harus ditolak")
    print("prep_reuse OK")


if __name__ == "__main__":
    _demo()
