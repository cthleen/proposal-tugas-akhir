"""Pasang semua trainer kustom (STPP, PLBalanced, Mean Teacher, BCP, AD-MT, CPS) ke paket nnunetv2 supaya ditemukan lewat `-tr <nama kelas>`.

    python -m common.install_trainers          # salin 7 file ke nnunetv2/training/nnUNetTrainer/
Dijalankan ulang setiap file trainer diubah (common.train menolak training bila salinan terpasang sudah usang).
Tidak mengimpor torch/nnunetv2.
"""
import importlib.util
import shutil
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]
FILES = [
    CODE / "common" / "nnUNetTrainerSSLBase.py",
    CODE / "common" / "nnUNetTrainer_500epochs_STPP.py",
    CODE / "common" / "nnUNetTrainer_500epochs_PLBalanced.py",
    CODE / "4_meanteacher" / "nnUNetTrainerMeanTeacher.py",
    CODE / "4_bcp" / "nnUNetTrainerBCP.py",
    CODE / "5_admt" / "nnUNetTrainerADMT.py",
    CODE / "5_cps" / "nnUNetTrainerCPS.py",
]


def _target():
    spec = importlib.util.find_spec("nnunetv2")
    return Path(spec.submodule_search_locations[0]) / "training" / "nnUNetTrainer" if spec else None


def install():
    dst = _target()
    if dst is None:
        raise SystemExit("nnunetv2 belum terpasang di Python ini")
    for f in FILES:
        shutil.copy2(f, dst / f.name)
    return dst


def stale():
    """Masalah pemasangan (kosong = salinan di paket nnunetv2 sama persis dengan file di code/)."""
    dst = _target()
    if dst is None:
        return ["nnunetv2 belum terpasang di Python ini"]
    return [f"{f.name} belum terpasang atau berbeda dari code/: jalankan python -m common.install_trainers"
            for f in FILES if not (dst / f.name).exists() or (dst / f.name).read_bytes() != f.read_bytes()]


if __name__ == "__main__":
    print("trainer dipasang ke", install())
