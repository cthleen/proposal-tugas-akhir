"""Pencatat hasil run: results/<skenario>/<YYYYMMDD-HHMMSS>/ dengan isi yang sama untuk semua skenario.

    run = runlog.new_run("2_25persen", {"trainer": config.TRAINER, "fold": config.FOLD})
    ...latih...
    runlog.copy_nnunet_logs(run, fold_dir)     # train_log.txt dan progress.png
    runlog.save_metrics(run, "val", rows)      # per_case_val.csv dan metrics_val.json
    runlog.finish_run(run)                     # status dan durasi
    runlog.mark_final(run)                     # hanya run final yang dibaca 6_evaluasi

Uji mandiri: dari folder code/, jalankan  python -m common.runlog
"""
import csv
import json
import platform
import shutil
import statistics
import subprocess
from datetime import datetime
from importlib import metadata
from pathlib import Path

from . import config

# Kolom tetap per kasus. Sama untuk semua skenario; ubah di sini saja bila rencana metrik berubah.
PER_CASE_COLUMNS = [
    "case_id", "has_cyst",
    "tumor_ref_ml", "tumor_pred_ml", "cyst_ref_ml", "cyst_pred_ml",
    "dice_kidney_masses", "dice_masses", "dice_tumor", "dice_cyst",
    "nsd_kidney_masses", "nsd_masses", "nsd_tumor",
    "hd95_kidney_masses", "hd95_masses", "hd95_tumor",
]
SCORE_COLUMNS = [c for c in PER_CASE_COLUMNS if c.split("_")[0] in ("dice", "nsd", "hd95")]
FINISH_STATUSES = ("done", "failed", "aborted")


def _write(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _version(pkg):
    try:
        return metadata.version(pkg)
    except metadata.PackageNotFoundError:
        return None


def _gpu():
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    return (r.stdout.strip() or None) if r.returncode == 0 else None


def _num(v):
    """Angka float, atau None untuk kosong/NaN."""
    return None if v is None or v == "" or v != v else float(v)


def new_run(scenario, cfg, results_dir=None):
    """Buat folder run baru (tidak pernah menimpa) dan tulis config.json + run.json."""
    if scenario not in config.SCENARIOS:
        raise ValueError(f"skenario tidak dikenal: {scenario!r}; pilih dari {list(config.SCENARIOS)}")
    now = datetime.now()
    run = Path(results_dir or config.RESULTS) / scenario / now.strftime("%Y%m%d-%H%M%S")
    run.mkdir(parents=True)  # FileExistsError bila dua run dibuat dalam detik yang sama
    _write(run / "config.json", cfg)
    _write(run / "run.json", {
        "scenario": scenario, "run_id": run.name, "status": "running", "final": False,
        "started": now.isoformat(timespec="seconds"), "finished": None, "duration_s": None,
        "host": platform.node(), "python": platform.python_version(),
        "versions": {p: _version(p) for p in ("nnunetv2", "torch", "nibabel", "numpy")},
        "gpu": _gpu(),
    })
    return run


def finish_run(run, status="done", **extra):
    """Tutup run: status, waktu selesai, durasi. `extra` (misalnya path artefak berat di server) ikut dicatat."""
    if status not in FINISH_STATUSES:
        raise ValueError(f"status harus salah satu dari {FINISH_STATUSES}")
    run = Path(run)
    info = _read(run / "run.json")
    end = datetime.now()
    duration = round((end - datetime.fromisoformat(info["started"])).total_seconds())
    info.update(extra, status=status, finished=end.isoformat(timespec="seconds"), duration_s=duration)
    _write(run / "run.json", info)


def copy_nnunet_logs(run, fold_dir):
    """Salin log training nnU-Net (semua training_log_*.txt digabung) dan progress.png ke folder run."""
    fold_dir, run = Path(fold_dir), Path(run)
    logs = sorted(fold_dir.glob("training_log_*.txt"))
    if not logs:
        raise FileNotFoundError(f"tidak ada training_log_*.txt di {fold_dir}")
    text = "\n".join(p.read_text(encoding="utf-8", errors="replace") for p in logs)
    (run / "train_log.txt").write_text(text, encoding="utf-8")
    if (fold_dir / "progress.png").exists():
        shutil.copy2(fold_dir / "progress.png", run / "progress.png")


def save_metrics(run, split, rows, allow_test=False):
    """Tulis per_case_<split>.csv dan metrics_<split>.json dengan kolom tetap; kembalikan ringkasannya.

    rows: satu dict per CT dengan semua kunci di PER_CASE_COLUMNS (None untuk yang tidak berlaku,
    misalnya dice_cyst pada CT tanpa kista). Data test hanya untuk evaluasi final (allow_test=True).
    """
    run = Path(run)
    if split not in ("val", "test"):
        raise ValueError("split harus 'val' atau 'test'")
    if split == "test" and not allow_test:
        raise PermissionError("data test hanya untuk evaluasi final: panggil dengan allow_test=True")
    for r in rows:
        missing = [c for c in PER_CASE_COLUMNS if c not in r]
        if missing:
            raise ValueError(f"{r.get('case_id')}: kolom hilang {missing}")
        if _num(r["tumor_ref_ml"]) is None or _num(r["tumor_pred_ml"]) is None:
            raise ValueError(f"{r['case_id']}: tumor_ref_ml dan tumor_pred_ml wajib diisi")
    with open(run / f"per_case_{split}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PER_CASE_COLUMNS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    metrics = {}
    for c in SCORE_COLUMNS:
        vals = [v for v in (_num(r[c]) for r in rows) if v is not None]
        metrics[c] = {"n": len(vals),
                      "mean": statistics.fmean(vals) if vals else None,
                      "median": statistics.median(vals) if vals else None}
    errors = [abs(_num(r["tumor_pred_ml"]) - _num(r["tumor_ref_ml"])) for r in rows]
    summary = {
        "split": split, "n_cases": len(rows), "metrics": metrics,
        "tumor_vol_mae_ml": statistics.fmean(errors) if errors else None,
        "cases_with_cyst": sum(int(r["has_cyst"]) == 1 for r in rows),
        "cyst_false_positive_cases": sum(int(r["has_cyst"]) == 0 and (_num(r["cyst_pred_ml"]) or 0) > 0 for r in rows),
    }
    _write(run / f"metrics_{split}.json", summary)
    return summary


def mark_final(run):
    """Tandai satu run sebagai final untuk skenarionya; run lain di skenario itu menjadi tidak final."""
    run = Path(run).resolve()
    for p in run.parent.glob("*/run.json"):
        info = _read(p)
        is_this = p.parent.resolve() == run
        if info["final"] != is_this:
            info["final"] = is_this
            _write(p, info)


def latest_run(scenario, results_dir=None, status="done"):
    """Run terbaru sebuah skenario dengan status tertentu (default: selesai), atau None."""
    base = Path(results_dir or config.RESULTS) / scenario
    runs = sorted(p.parent for p in base.glob("*/run.json") if _read(p)["status"] == status)
    return runs[-1] if runs else None


def add_info(run, **kv):
    """Tambah catatan ke run.json (misalnya path prediksi di server)."""
    info = _read(Path(run) / "run.json")
    info.update(kv)
    _write(Path(run) / "run.json", info)


def final_run(scenario, results_dir=None):
    """Folder run final sebuah skenario, atau None bila belum ada."""
    for p in sorted((Path(results_dir or config.RESULTS) / scenario).glob("*/run.json")):
        if _read(p)["final"]:
            return p.parent
    return None


def _demo():
    import tempfile
    blank = dict.fromkeys(PER_CASE_COLUMNS)
    rows = [
        {**blank, "case_id": "case_00001", "has_cyst": 1, "tumor_ref_ml": 10.0, "tumor_pred_ml": 12.0,
         "cyst_ref_ml": 2.0, "cyst_pred_ml": 1.0, "dice_tumor": 0.8, "dice_cyst": 0.5},
        {**blank, "case_id": "case_00002", "has_cyst": 0, "tumor_ref_ml": 5.0, "tumor_pred_ml": 4.0,
         "cyst_ref_ml": 0.0, "cyst_pred_ml": 0.5, "dice_tumor": 0.6},
    ]
    with tempfile.TemporaryDirectory() as tmp:
        run = new_run("2_25persen", {"seed": 42}, tmp)
        s = save_metrics(run, "val", rows)
        assert s["tumor_vol_mae_ml"] == 1.5 and s["cases_with_cyst"] == 1 and s["cyst_false_positive_cases"] == 1
        assert abs(s["metrics"]["dice_tumor"]["mean"] - 0.7) < 1e-9 and s["metrics"]["dice_cyst"]["n"] == 1
        finish_run(run, path_checkpoint="/server/contoh")
        mark_final(run)
        assert final_run("2_25persen", tmp) == run and _read(run / "run.json")["status"] == "done"
        assert latest_run("2_25persen", tmp) == run and latest_run("2_25persen", tmp, "failed") is None
        add_info(run, path_pred_val="/server/pred")
        assert _read(run / "run.json")["path_pred_val"] == "/server/pred"
        assert {p.name for p in run.iterdir()} == {"run.json", "config.json", "per_case_val.csv", "metrics_val.json"}
        for bad, exc in ((lambda: save_metrics(run, "test", rows), PermissionError),
                         (lambda: save_metrics(run, "val", [{"case_id": "x"}]), ValueError),
                         (lambda: new_run("skenario_salah", {}, tmp), ValueError)):
            try:
                bad()
            except exc:
                continue
            raise SystemExit("seharusnya ditolak")
    print("runlog OK")


if __name__ == "__main__":
    _demo()
