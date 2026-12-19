"""Satu tempat untuk angka, nama, dan path proyek. Notebook hanya mengimpor dari sini.

Nilai bertanda 'usulan' cukup diubah di file ini; jangan menyalinnya ke notebook.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]       # folder proyek (proposal-tugas-akhir)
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


def labeled_file(scenario=None):
    """Path file JSON subset berlabel untuk suatu skenario (bawaan: labeled_25.json)."""
    key = SCENARIOS[scenario].get("labels", "25") if scenario else "25"
    return SPLITS / LABEL_FILES[key]


def child_env(scenario=None):
    """Lingkungan untuk perintah nnU-Net: folder Python yang sedang dipakai ditaruh di depan PATH."""
    import sys
    env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
    if scenario is not None:
        env["SSL_LABELED_JSON"] = str(labeled_file(scenario))
    elif "SSL_LABELED_JSON" not in env:
        env["SSL_LABELED_JSON"] = str(SPLITS / LABEL_FILES["25"])
    return env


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
# Lengan 10% (keputusan bimbingan 2026-12-11: celah 25%->100% terlalu kecil). Subset 10% diambil DI DALAM 86 CT 25%
# (nested, stratifikasi sama, seed sama) -> splits/labeled_10.json; file split lama tidak diubah.
N_LABELED_10 = 34                                 # round(10% x 342)
N_UNLABELED_10 = 308                              # 342 - 34
N_PSEUDO_SELECTED_10 = 154                        # 50% dari 308
LABEL_FILES = {"25": "labeled_25.json", "10": "labeled_10.json"}
NNUNET_CONFIG = "3d_fullres"
PLANS = "nnUNetPlans"                             # nama plans sama di semua dataset (disalin dari dataset 25persen)
FOLD = 0                                          # 1 fold, split buatan sendiri (splits_final.json)
TRAINER_500 = "nnUNetTrainer_500epochs"           # ada di nnU-Net 2.8.1
TRAINER_500_STPP = "nnUNetTrainer_500epochs_STPP"         # simpan 3 checkpoint (167, 333, 500) untuk S-PLstab
TRAINER_500_PLBAL = "nnUNetTrainer_500epochs_PLBalanced"  # offline balanced GT:Pseudo = 1:1 via sampling_probabilities
TRAINER_1000 = "nnUNetTrainer"                    # trainer bawaan = 1000 epoch
SSL_TRAINERS = (
    "nnUNetTrainerMeanTeacher",
    "nnUNetTrainerBCP",
    "nnUNetTrainerADMT",
    "nnUNetTrainerCPS",
)
LABELED_JSON_TRAINERS = (TRAINER_500_PLBAL, *SSL_TRAINERS)  # semua trainer yang membaca SSL_LABELED_JSON
CUSTOM_TRAINERS = (TRAINER_500_STPP, TRAINER_500_PLBAL, *SSL_TRAINERS)  # dipasang lewat common.install_trainers

# Dataset nnU-Net (usulan ID; nama lengkap Dataset<ID>_<nama>).
DATASETS = {
    "100persen": (501, "KiTS23_100persen"),       # 342 train + 73 val, label asli
    "25persen": (502, "KiTS23_25persen"),         # 86 train + 73 val; sumber plans untuk dataset lain
    "pl_semua": (503, "KiTS23_PL_semua"),         # 86 asli + 256 pseudo-label + 73 val
    "pl_yakin": (504, "KiTS23_PL_yakin"),         # 86 asli + 128 pseudo-label + 73 val
    "ssl": (506, "KiTS23_SSL"),                   # 86 berlabel + 256 tanpa label (mask kosong) + 73 val (lengan 25%)
    "10persen": (507, "KiTS23_10persen"),         # 34 train + 73 val, label asli (seed 42)
    "pl_semua_10": (508, "KiTS23_PL_semua_10"),   # 34 asli + 308 M_i3 S-10 baru (seed 42) + 73 val; dipakai S-PL & SSL online
    "pl_yakin_10": (509, "KiTS23_PL_yakin_10"),   # 34 asli + 154 pseudo-label (lama/u-score, seed 42) + 73 val
    "ssl_10": (514, "KiTS23_SSL_10"),             # (cadangan/ablasi fg=0.0) 34 berlabel + 308 mask kosong (seed 42) + 73 val
    "plstab_10": (515, "KiTS23_PLstab_10"),       # 34 asli + 154 pseudo-label S-PLstab top 50% (seed 42) + 73 val
    "pl_acak_10": (516, "KiTS23_PL_acak_10"),     # 34 asli + 154 pseudo-label acak 50% (seed 42) + 73 val
}
PLANS_SOURCE = "25persen"
# Preprocessed dataset yang dipakai ulang untuk dataset turunan (gambar identik, plans sama): 342 train + 73 val, label asli.
PREP_REUSE_SOURCE = "100persen"

# Skenario: id folder (sama di results/; code/ memakai folder induknya) -> dataset dan trainer.
SCENARIOS = {
    # ---- Batas atas (100% label) ----
    "1a_100persen_1000ep": {"s": "S-100 (1000ep)", "dataset": "100persen", "trainer": TRAINER_1000,
                            "desc": "342 CT berlabel, 1000 epoch (referensi sensitivitas default nnU-Net)"},
    "1b_100persen_500ep": {"s": "S-100", "dataset": "100persen", "trainer": TRAINER_500,
                           "desc": "342 CT berlabel, 500 epoch (batas atas anggaran bersama)"},
    # ---- Skenario lama lengan 25% (dipertahankan untuk backward-compatibility) ----
    "2_25persen": {"s": "S1", "dataset": "25persen", "trainer": TRAINER_500, "labels": "25",
                   "desc": "86 CT berlabel, 500 epoch (lengan 25% lama)"},
    "3a_pseudolabel_semua": {"s": "S2", "dataset": "pl_semua", "trainer": TRAINER_500, "labels": "25",
                             "desc": "86 asli + 256 pseudo-label (lengan 25% lama)"},
    "3b_pseudolabel_yakin": {"s": "S2+", "dataset": "pl_yakin", "trainer": TRAINER_500, "labels": "25",
                             "desc": "86 asli + 128 pseudo-label paling yakin (lengan 25% lama)"},
    "4_meanteacher": {"s": "S3", "dataset": "ssl", "trainer": "nnUNetTrainerMeanTeacher", "labels": "25",
                      "desc": "Mean Teacher: 86 berlabel + 256 tanpa label, 500 epoch; model final = teacher"},
    "5_cps": {"s": None, "dataset": "ssl", "trainer": "nnUNetTrainerCPS", "labels": "25",
              "desc": "3D-CPS (lengan 25%): 86 berlabel + 256 tanpa label, 500 epoch; model final = A"},
    # ---- Skenario inti baru lengan 10% (34 berlabel + 308 tanpa label, 500 epoch, seed 42) ----
    "2_10persen": {"s": "S-10", "dataset": "10persen", "trainer": TRAINER_500_STPP, "labels": "10", "seed": 42,
                   "desc": "34 CT berlabel, 500 epoch; simpan 3 checkpoint (167, 333, 500) untuk S-PLstab"},
    "3a_pseudolabel_semua_10": {"s": "S-PL", "dataset": "pl_semua_10", "trainer": TRAINER_500_PLBAL, "labels": "10", "seed": 42,
                                "desc": "34 asli + 308 pseudo-label M_i3 S-10 baru, balanced GT:Pseudo = 1:1"},
    "3b_plstab_10": {"s": "S-PLstab", "dataset": "plstab_10", "trainer": TRAINER_500_PLBAL, "labels": "10", "seed": 42,
                     "desc": "S-PLstab (adaptasi Tahap 1 ST++, Yang dkk. CVPR 2022): 34 asli + 154 pseudo-label paling stabil, balanced 1:1"},
    "3c_pseudolabel_acak_10": {"s": "S-PLrand", "dataset": "pl_acak_10", "trainer": TRAINER_500_PLBAL, "labels": "10", "seed": 42,
                               "desc": "Kontrol acak 50%: 34 asli + 154 pseudo-label acak (seed tetap), balanced 1:1"},
    "4_bcp_10": {"s": "S-BCP", "dataset": "pl_semua_10", "trainer": "nnUNetTrainerBCP", "labels": "10", "seed": 42,
                 "pretrain_from": "2_10persen",
                 "desc": "BCP 3D region-based (Bai dkk., CVPR 2023): pretrain wajib S-10, tr_tf seragam, lokasi M_i3 (target U dibuang), 500 epoch; model final = student"},
    "5_admt_10": {"s": "S-AD-MT", "dataset": "pl_semua_10", "trainer": "nnUNetTrainerADMT", "labels": "10", "seed": 42,
                  "desc": "AD-MT 3D region-based (Zhao dkk., ECCV 2024): weak_tf crop+mirror, RPA+CCM, lokasi M_i3 (target U dibuang), 500 epoch; model final = student"},
    "6_cps_10": {"s": "S-CPS", "dataset": "pl_semua_10", "trainer": "nnUNetTrainerCPS", "labels": "10", "seed": 42,
                 "desc": "3D-CPS (Huang Y. dkk., 2022): input tr_tf identik A & B tanpa derau, ramp linear 0->0.5, lokasi M_i3 (target U dibuang), 500 epoch; model final = A"},
    # ---- Skenario lama lengan 10% (dipertahankan untuk backward-compatibility) ----
    "3b_pseudolabel_yakin_10": {"s": "S2+-10", "dataset": "pl_yakin_10", "trainer": TRAINER_500, "labels": "10", "seed": 42,
                                "desc": "34 asli + 154 pseudo-label paling yakin (u-score lama, seed 42)"},
}

# Pengulangan lengan 10% pada 3 subset label (seed 42, 8760, 432; 4215 = cadangan).
SEEDS_10 = (42, 8760, 432)
SEED_10_SPARE = 4215
for _i, _seed in enumerate(SEEDS_10[1:]):
    _t = f"_s{_seed}"
    _base_new = 520 + 4 * _i  # 520-523 untuk s8760, 524-527 untuk s432
    LABEL_FILES["10" + _t] = f"labeled_10{_t}.json"
    # ID dataset lama (510-513) dipertahankan untuk backward-compatibility
    DATASETS["10persen" + _t] = (510 + 2 * _i, "KiTS23_10persen" + _t)
    DATASETS["pl_yakin_10" + _t] = (511 + 2 * _i, "KiTS23_PL_yakin_10" + _t)
    # ID dataset baru untuk skenario inti lengan 10%
    DATASETS["pl_semua_10" + _t] = (_base_new, "KiTS23_PL_semua_10" + _t)
    DATASETS["plstab_10" + _t] = (_base_new + 1, "KiTS23_PLstab_10" + _t)
    DATASETS["pl_acak_10" + _t] = (_base_new + 2, "KiTS23_PL_acak_10" + _t)
    DATASETS["ssl_10" + _t] = (_base_new + 3, "KiTS23_SSL_10" + _t)

    SCENARIOS["2_10persen" + _t] = {
        **SCENARIOS["2_10persen"], "dataset": "10persen" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"34 CT berlabel (subset seed {_seed}), 500 epoch; simpan 3 checkpoint (167, 333, 500) untuk S-PLstab"}
    SCENARIOS["3a_pseudolabel_semua_10" + _t] = {
        **SCENARIOS["3a_pseudolabel_semua_10"], "dataset": "pl_semua_10" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"34 asli + 308 pseudo-label M_i3 S-10 baru, balanced 1:1 (subset seed {_seed})"}
    SCENARIOS["3b_plstab_10" + _t] = {
        **SCENARIOS["3b_plstab_10"], "dataset": "plstab_10" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"S-PLstab (adaptasi Tahap 1 ST++): 34 asli + 154 pseudo-label paling stabil, balanced 1:1 (subset seed {_seed})"}
    SCENARIOS["3c_pseudolabel_acak_10" + _t] = {
        **SCENARIOS["3c_pseudolabel_acak_10"], "dataset": "pl_acak_10" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"Kontrol acak 50%: 34 asli + 154 pseudo-label acak, balanced 1:1 (subset seed {_seed})"}
    SCENARIOS["4_bcp_10" + _t] = {
        **SCENARIOS["4_bcp_10"], "dataset": "pl_semua_10" + _t, "labels": "10" + _t, "seed": _seed,
        "pretrain_from": "2_10persen" + _t,
        "desc": f"BCP 3D region-based (subset seed {_seed}): pretrain wajib S-10, tr_tf seragam, lokasi M_i3 (target U dibuang), 500 epoch; model final = student"}
    SCENARIOS["5_admt_10" + _t] = {
        **SCENARIOS["5_admt_10"], "dataset": "pl_semua_10" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"AD-MT 3D region-based (subset seed {_seed}): weak_tf crop+mirror, RPA+CCM, lokasi M_i3 (target U dibuang), 500 epoch; model final = student"}
    SCENARIOS["6_cps_10" + _t] = {
        **SCENARIOS["6_cps_10"], "dataset": "pl_semua_10" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"3D-CPS (subset seed {_seed}): input tr_tf identik A & B tanpa derau, ramp linear 0->0.5, lokasi M_i3 (target U dibuang), 500 epoch; model final = A"}
    SCENARIOS["3b_pseudolabel_yakin_10" + _t] = {
        **SCENARIOS["3b_pseudolabel_yakin_10"], "dataset": "pl_yakin_10" + _t, "labels": "10" + _t, "seed": _seed,
        "desc": f"34 asli + 154 pseudo-label paling yakin (u-score lama, subset seed {_seed})"}

# Bagian data yang diprediksi: default TTA dan probabilitas (rencana: TTA nyala untuk evaluasi, mati untuk pseudo-label).
PREDICT_DEFAULTS = {
    "val": {"tta": True, "probs": False},
    "test": {"tta": True, "probs": False},
    "unlabeled": {"tta": False, "probs": True},
}

assert sum(SPLIT.values()) == 489 and N_LABELED + N_UNLABELED == SPLIT["train"]
assert N_LABELED_10 + N_UNLABELED_10 == SPLIT["train"]
assert len({did for did, _ in DATASETS.values()}) == len(DATASETS), "ID dataset nnU-Net duplikat"
