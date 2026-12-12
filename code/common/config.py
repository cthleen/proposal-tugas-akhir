"""Satu tempat untuk angka, nama, dan path proyek. Notebook hanya mengimpor dari sini.

Nilai bertanda 'usulan' cukup diubah di file ini; jangan menyalinnya ke notebook.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]       # folder 1NEW
RESULTS = ROOT / "results"
SPLITS = ROOT / "splits"                          # dibuat oleh code/0_setup
DATASET = ROOT / "dataset"                        # image/, segmentation/, manifest.csv, case_stats.csv

# Path di server, diisi lewat variabel lingkungan (tiga pertama juga dibutuhkan nnU-Net sendiri).
NNUNET_RAW = os.environ.get("nnUNet_raw")
NNUNET_PREPROCESSED = os.environ.get("nnUNet_preprocessed")
NNUNET_RESULTS = os.environ.get("nnUNet_results")
# Prediksi mentah (berat) disimpan di luar results/; default: di samping nnUNet_results.
PREDICTIONS = Path(os.environ.get("PREDICTIONS_DIR") or
                   (Path(NNUNET_RESULTS).parent / "predictions" if NNUNET_RESULTS else ROOT / "predictions"))

# ===== ISI DI SINI (atau lewat variabel lingkungan KITS23_DIR) =====
# Folder KiTS23 asli, yaitu folder yang berisi case_00000/, case_00001/, ... dan tiap case_XXXXX/ berisi
# imaging.nii.gz + segmentation.nii.gz. Contoh bentuknya:
#     kits23/
#       dataset/              <- ISI path ke folder ini
#         case_00000/imaging.nii.gz, segmentation.nii.gz
#         case_00001/ ...
KITS23_PLACEHOLDER = "ISI_PATH_KE/kits23/dataset"
KITS23_DIR = Path(os.environ.get("KITS23_DIR") or KITS23_PLACEHOLDER)
# Opsional (uji eksternal RCC-AID, bukan syarat): folder berisi images/ dan annotations/ (<nama>_seg.nii.gz).
RCCAID_DIR = Path(os.environ["RCCAID_DIR"]) if os.environ.get("RCCAID_DIR") else None
# ===================================================================

DEVICE = os.environ.get("NNUNET_DEVICE", "cuda")   # "cpu" hanya untuk smoke test


def child_env():
    """Lingkungan untuk perintah nnU-Net: folder Python yang sedang dipakai ditaruh di depan PATH."""
    import sys
    return {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", ""),
            "SSL_LABELED_JSON": str(SPLITS / "labeled_25.json")}   # dibaca trainer Mean Teacher dan CPS


def resolve(cmd):
    """Ganti nama perintah dengan path lengkapnya dari PATH child_env (di Windows subprocess mengabaikan PATH baru)."""
    import shutil
    exe = shutil.which(cmd[0], path=child_env()["PATH"])
    return [exe or cmd[0], *cmd[1:]]


NNUNET_VERSION = "2.8.1"                          # nnU-Net v2 terbaru di PyPI (dicek 2026-11-29)
SOURCES = ("kits23",)                             # sumber data eksperimen (keputusan 2026-11-29); RCC-AID hanya uji eksternal opsional
SEED = 42                                         # usulan; untuk split dan pemilihan subset
SPLIT = {"train": 342, "val": 73, "test": 74}     # per pasien, 70/15/15, total 489 CT KiTS23
N_LABELED = 86                                    # 25% dari train
N_UNLABELED = 256                                 # 342 - 86
N_PSEUDO_SELECTED = 128                           # 50% dari 256
# Lengan 10% (keputusan bimbingan 2026-12-11: celah 25%→100% terlalu kecil). Subset 10% diambil DI DALAM 86 CT 25%
# (nested, stratifikasi sama, seed sama) -> splits/labeled_10.json; file split lama tidak diubah.
N_LABELED_10 = 34                                 # round(10% x 342)
LABEL_FILES = {"25": "labeled_25.json", "10": "labeled_10.json"}
NNUNET_CONFIG = "3d_fullres"
PLANS = "nnUNetPlans"                             # nama plans sama di semua dataset (disalin dari dataset 25persen)
FOLD = 0                                          # 1 fold, split buatan sendiri (splits_final.json)
TRAINER_500 = "nnUNetTrainer_500epochs"           # ada di nnU-Net 2.8.1
TRAINER_1000 = "nnUNetTrainer"                    # trainer bawaan = 1000 epoch
SSL_TRAINERS = ("nnUNetTrainerMeanTeacher", "nnUNetTrainerCPS")   # trainer kustom, dipasang lewat common.install_trainers

# Dataset nnU-Net (usulan ID; nama lengkap Dataset<ID>_<nama>).
DATASETS = {
    "100persen": (501, "KiTS23_100persen"),       # 342 train + 73 val, label asli
    "25persen": (502, "KiTS23_25persen"),         # 86 train + 73 val; sumber plans untuk dataset lain
    "pl_semua": (503, "KiTS23_PL_semua"),         # 86 asli + 256 pseudo-label + 73 val
    "pl_yakin": (504, "KiTS23_PL_yakin"),         # 86 asli + 128 pseudo-label + 73 val
    "ssl": (506, "KiTS23_SSL"),                   # 86 berlabel + 256 tanpa label (mask kosong) + 73 val (Mean Teacher, CPS)
    "10persen": (507, "KiTS23_10persen"),         # 34 train + 73 val, label asli (subset dari 86)
    "pl_semua_10": (508, "KiTS23_PL_semua_10"),   # 34 asli + 308 pseudo-label (model 10%) + 73 val
    "pl_yakin_10": (509, "KiTS23_PL_yakin_10"),   # 34 asli + 154 pseudo-label paling yakin + 73 val
}
PLANS_SOURCE = "25persen"
# Preprocessed dataset yang dipakai ulang untuk dataset turunan (gambar identik, plans sama): 342 train + 73 val, label asli.
PREP_REUSE_SOURCE = "100persen"

# Skenario: id folder (sama di results/; code/ memakai folder induknya) -> dataset dan trainer.
# Kode S = nama di dokumen rencana 26-27 Nov.
SCENARIOS = {
    "1a_100persen_1000ep": {"s": "S4", "dataset": "100persen", "trainer": TRAINER_1000,
                            "desc": "342 CT berlabel, 1000 epoch (batas atas)"},
    "1b_100persen_500ep": {"s": "S4", "dataset": "100persen", "trainer": TRAINER_500,
                           "desc": "342 CT berlabel, 500 epoch (batas atas)"},
    "2_25persen": {"s": "S1", "dataset": "25persen", "trainer": TRAINER_500,
                   "desc": "86 CT berlabel, 500 epoch (batas bawah; pembuat pseudo-label)"},
    "3a_pseudolabel_semua": {"s": "S2", "dataset": "pl_semua", "trainer": TRAINER_500,
                             "desc": "86 asli + 256 pseudo-label"},
    "3b_pseudolabel_yakin": {"s": "S2+", "dataset": "pl_yakin", "trainer": TRAINER_500,
                             "desc": "86 asli + 128 pseudo-label paling yakin"},
    "4_meanteacher": {"s": "S3", "dataset": "ssl", "trainer": "nnUNetTrainerMeanTeacher",
                      "desc": "Mean Teacher: 86 berlabel + 256 tanpa label, 500 epoch; model final = teacher"},
    "5_cps": {"s": None, "dataset": "ssl", "trainer": "nnUNetTrainerCPS",
              "desc": "Cross Pseudo Supervision: 86 berlabel + 256 tanpa label, 500 epoch; model final = A"},
    "2_10persen": {"s": "S1-10", "dataset": "10persen", "trainer": TRAINER_500, "labels": "10",
                   "desc": "34 CT berlabel, 500 epoch (batas bawah lengan 10%; pembuat pseudo-label)"},
    "3a_pseudolabel_semua_10": {"s": "S2-10", "dataset": "pl_semua_10", "trainer": TRAINER_500, "labels": "10",
                                "desc": "34 asli + 308 pseudo-label (model 10%)"},
    "3b_pseudolabel_yakin_10": {"s": "S2+-10", "dataset": "pl_yakin_10", "trainer": TRAINER_500, "labels": "10",
                                "desc": "34 asli + 154 pseudo-label paling yakin (model 10%)"},
}

# Pengulangan lengan 10% dengan subset label lain (keputusan 2026-12-12, sebelum training): seed diundi acak sekali
# (secrets.randbelow(10000) -> 8760, 432, 4215). Seed 42 = run lengan 10% yang sudah ada (labeled_10.json, 507-509).
# Per seed: 34 CT dipilih ulang di dalam 86 CT 25% (stratifikasi sama), baseline 10%, pseudo-label model itu sendiri,
# 3b (154 paling yakin). 3a tidak diulang (sudah jelas merugikan). 4215 = cadangan bila satu seed gagal.
SEEDS_10 = (42, 8760, 432)
SEED_10_SPARE = 4215
for _i, _seed in enumerate(SEEDS_10[1:]):
    _t = f"_s{_seed}"
    LABEL_FILES["10" + _t] = f"labeled_10{_t}.json"
    DATASETS["10persen" + _t] = (510 + 2 * _i, "KiTS23_10persen" + _t)
    DATASETS["pl_yakin_10" + _t] = (511 + 2 * _i, "KiTS23_PL_yakin_10" + _t)
    SCENARIOS["2_10persen" + _t] = {**SCENARIOS["2_10persen"], "dataset": "10persen" + _t, "labels": "10" + _t,
                                   "desc": f"34 CT berlabel (subset seed {_seed}), 500 epoch; pembuat pseudo-label"}
    SCENARIOS["3b_pseudolabel_yakin_10" + _t] = {**SCENARIOS["3b_pseudolabel_yakin_10"], "dataset": "pl_yakin_10" + _t,
                                                 "labels": "10" + _t,
                                                 "desc": f"34 asli + 154 pseudo-label paling yakin (subset seed {_seed})"}

# Bagian data yang diprediksi: default TTA dan probabilitas (rencana: TTA nyala untuk evaluasi, mati untuk pseudo-label).
PREDICT_DEFAULTS = {
    "val": {"tta": True, "probs": False},
    "test": {"tta": True, "probs": False},
    "unlabeled": {"tta": False, "probs": True},
}

assert sum(SPLIT.values()) == 489 and N_LABELED + N_UNLABELED == SPLIT["train"]
