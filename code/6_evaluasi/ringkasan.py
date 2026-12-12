"""Tulis results/README.md: tabel ringkasan semua skenario yang sudah punya run selesai.

    python 6_evaluasi/ringkasan.py          (dari code/)

Sumber: results/<skenario>/<run>/{run.json, nnunet_val_summary.json, stdout.log} dan training_log_*.txt di folder fold
nnU-Net (path_fold_dir di run.json). Dice = Dice validasi nnU-Net (73 CT val, TTA nyala, checkpoint_final).
Bila satu skenario punya beberapa run (mis. dilanjutkan dengan --resume), durasi = jumlah durasi semua run-nya.
Tidak membaca data test.
"""
import json
import re
import statistics
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import config, runlog  # noqa: E402

REG = {"(1, 2, 3)": "ginjal+massa", "(2, 3)": "massa", "2": "tumor"}
REF = [  # knowledge.md §4 (angka Cowork; split dan data berbeda -> bukan perbandingan langsung)
    ("nnU-Net default, 5-fold CV, KiTS23, 100% label", 0.967, 0.837, 0.797),
    ("Krenzer dkk. (preprint), 10% label, baseline nnU-Net", 0.942, 0.727, 0.674),
    ("Perkiraan Cowork S4 (bukan hasil)", "0,95–0,96", "0,78–0,84", "0,73–0,80"),
]


def fmt(x, n=4):
    return f"{x:.{n}f}".replace(".", ",") if isinstance(x, float) else str(x)


def runs_of(sc):
    d = config.RESULTS / sc
    return sorted(p for p in d.iterdir() if (p / "run.json").exists()) if d.is_dir() else []


def nnunet_logs(fold_dir):
    """(epoch terbaik EMA, nilai, median waktu/epoch, jumlah epoch, NaN?) dari semua training_log di folder fold."""
    best_ep, best, times, last_ep, nan = None, None, [], None, False
    for f in sorted(Path(fold_dir).glob("training_log_*.txt")):
        ep = None
        for line in f.read_text(errors="ignore").splitlines():
            m = re.search(r"Epoch (\d+)\s*$", line)
            if m:
                ep = last_ep = int(m.group(1))
            m = re.search(r"New best EMA pseudo Dice: ([\d.]+)", line)
            if m:
                best_ep, best = ep, float(m.group(1))
            m = re.search(r"Epoch time: ([\d.]+) s", line)
            if m:
                times.append(float(m.group(1)))
            if re.search(r"\bnan\b", line, re.I):
                nan = True
    return best_ep, best, (statistics.median(times[1:]) if len(times) > 1 else None), last_ep, nan


def wandb_url(run):
    log = run / "stdout.log"
    m = re.findall(r"View run at:?\s*\S*?(https://\S+/runs/\w+)", log.read_text(errors="ignore")) if log.exists() else []
    return re.sub(r"\x1b\[[0-9;]*m", "", m[-1]) if m else "–"


def scenario_row(sc):
    rs = runs_of(sc)
    if not rs:
        return None
    infos = [json.loads((r / "run.json").read_text()) for r in rs]
    done = [r for r, i in zip(rs, infos) if i.get("status") == "done"]
    last = done[-1] if done else rs[-1]
    info = json.loads((last / "run.json").read_text())
    summ = last / "nnunet_val_summary.json"
    dice = {}
    per_case = {}
    if summ.exists():
        s = json.loads(summ.read_text())
        dice = {REG[k]: v["Dice"] for k, v in s["mean"].items() if k in REG}
        dice["rata-rata"] = s["foreground_mean"]["Dice"]
        for c in s["metric_per_case"]:
            cid = Path(c["reference_file"]).name.replace(".nii.gz", "")
            per_case[cid] = {REG[k]: v["Dice"] for k, v in c["metrics"].items() if k in REG}
    best_ep, best, t_med, last_ep, nan = nnunet_logs(info.get("path_fold_dir", ""))
    dur = sum(i.get("duration_s") or 0 for i in infos)
    statuses = [i.get("status") for i in infos]
    return {"sc": sc, "s": config.SCENARIOS[sc]["s"], "desc": config.SCENARIOS[sc]["desc"], "status": info.get("status"),
            "statuses": statuses, "runs": [r.name for r in rs], "folder": f"results/{sc}/{last.name}/",
            "dur_h": dur / 3600, "wandb": next((u for u in (wandb_url(r) for r in reversed(rs)) if u != "–"), "–"),
            "dice": dice, "per_case": per_case, "best_ep": best_ep, "best": best, "t_med": t_med,
            "last_ep": last_ep, "nan": nan}


def paired(a, b):
    """Selisih Dice per CT (b − a) pada CT val yang sama."""
    ids = sorted(set(a["per_case"]) & set(b["per_case"]))
    out = {}
    for r in ("ginjal+massa", "massa", "tumor"):
        d = [b["per_case"][c][r] - a["per_case"][c][r] for c in ids
             if a["per_case"][c].get(r) is not None and b["per_case"][c].get(r) is not None]
        if d:
            out[r] = (statistics.mean(d), statistics.median(d), sum(x > 0 for x in d), sum(x < 0 for x in d), len(d))
    return out


def dist(csv_path, key):
    """(>=0,9, 0,5-0,9, <0,5) jumlah CT untuk satu kolom Dice di csv per CT."""
    import csv
    x = [float(r[key]) for r in csv.DictReader(open(csv_path))]
    return sum(v >= 0.9 for v in x), sum(0.5 <= v < 0.9 for v in x), sum(v < 0.5 for v in x), statistics.median(x)


def main():
    rows = [r for r in (scenario_row(sc) for sc in config.SCENARIOS) if r]
    by = {r["sc"]: r for r in rows}
    lr = runlog.latest_run("2_25persen")
    pl_dir = lr / "pseudolabel" if lr else None
    rep = json.loads((pl_dir / "report.json").read_text()) if pl_dir and (pl_dir / "report.json").exists() else None
    KEYS = ("ginjal+massa", "massa", "tumor")

    def cells(vals):
        vals = list(vals)
        return " | ".join(fmt(v, 3) for v in vals) + f" | {fmt(statistics.mean(vals), 3)}"

    L = ["# Ringkasan hasil: segmentasi ginjal, tumor, kista (KiTS23, nnU-Net 3d_fullres)", "",
         f"_Dibuat otomatis oleh `code/6_evaluasi/ringkasan.py` ({datetime.now():%Y-%m-%d %H:%M}); jangan diedit manual._", "",
         "## Istilah singkat", "",
         "- **Dice**: kemiripan prediksi dengan ground truth (mask asli dari dokter), 0 = meleset total, 1 = sama persis. "
         "Di tabel ini Dice dihitung per CT lalu dirata-rata.",
         "- **Region**: *ginjal+massa* = seluruh ginjal termasuk tumor dan kista; *massa* = tumor + kista; *tumor* = tumor saja.",
         "- **Model 25%**: nnU-Net dilatih dengan 86 CT berlabel. **Model 100%**: dilatih dengan 342 CT berlabel "
         "(86 + 256). Keduanya 500 epoch.",
         "- **Pseudo-label**: prediksi model 25% pada 256 CT yang diperlakukan sebagai *tanpa label*; dipakai sebagai "
         "label pengganti untuk melatih skenario 3a/3b.",
         "- **Skor u**: tingkat keraguan model per CT (berapa banyak voxel dengan probabilitas 0,1–0,9), dihitung tanpa "
         "melihat ground truth. u kecil = model yakin.",
         "- **TTA** (test-time augmentation): CT diprediksi 8 kali (asli + dibalik di tiap sumbu) lalu dirata-rata. "
         "*Nyala* untuk evaluasi resmi; *mati* untuk pseudo-label (8× lebih cepat, probabilitas murni untuk skor u).",
         "- **73 CT val**: data uji yang sama untuk semua model; tidak pernah dipakai melatih model mana pun. "
         "Data test (74 CT) belum disentuh.", "",
         "## Tabel utama: semua dibandingkan dengan ground truth", "",
         "| # | Model | Diuji pada | n CT | TTA | Untuk apa | Dice ginjal+massa | Dice massa | Dice tumor | Rata-rata |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    n = 0

    def add(model, data, cnt, tta, purpose, vals):
        nonlocal n
        n += 1
        L.append(f"| {n} | {model} | {data} | {cnt} | {tta} | {purpose} | {cells(vals)} |")

    ARMS = [  # (persen, n asli, n tanpa label, skenario S1, 3a, 3b)
        ("25%", 86, 256, "2_25persen", "3a_pseudolabel_semua", "3b_pseudolabel_yakin"),
        ("10%", 34, 308, "2_10persen", "3a_pseudolabel_semua_10", "3b_pseudolabel_yakin_10"),
    ]
    dk = ("dice_KM", "dice_M", "dice_T")
    has = lambda sc: sc in by and by[sc]["dice"]  # noqa: E731
    if has("1b_100persen_500ep"):
        add("**100%** (342 CT asli)", "73 CT val", 73, "nyala", "batas atas", (by["1b_100persen_500ep"]["dice"][k] for k in KEYS))
    pending = []
    for pct, n_real, n_unl, s1, s3a, s3b in ARMS:
        n_sel = n_unl // 2
        for sc, name, purpose in ((s1, f"**{pct}** ({n_real} CT asli)", "batas bawah"),
                                  (s3a, f"**3a-{pct}**: {n_real} asli + {n_unl} pseudo-label", "eksperimen pseudo-label"),
                                  (s3b, f"**3b-{pct}**: {n_real} asli + {n_sel} pseudo-label paling yakin", "eksperimen pseudo-label")):
            if has(sc):
                add(name, "73 CT val", 73, "nyala", purpose, (by[sc]["dice"][k] for k in KEYS))
            else:
                pending.append(sc)
        r = runlog.latest_run(s1)
        f = r / "pseudolabel" / "report.json" if r else None
        if f and f.exists():
            rp = json.loads(f.read_text())
            if "val" in rp:
                add(f"{pct}", "73 CT val", rp["val"]["n"], "mati", "cek skor u", (rp["val"]["dice_mean"][k] for k in dk))
            u = rp.get("unlabeled")
            if u:
                add(f"{pct} → **pseudo-label**", f"{u['n']} CT (data latih 3a-{pct})", u["n"], "mati",
                    f"kualitas pseudo-label 3a-{pct}", (u["dice_mean"][k] for k in dk))
                if "selected" in u:
                    add(f"{pct} → pseudo-label", f"{n_sel} CT u terkecil (data latih 3b-{pct})", n_sel, "mati",
                        f"kualitas pseudo-label 3b-{pct}", (u["selected"][k] for k in dk))
                    add(f"{pct} → pseudo-label", f"{n_unl - n_sel} CT u terbesar (dibuang di 3b-{pct})", n_unl - n_sel,
                        "mati", "pembanding seleksi", (u["discarded"][k] for k in dk))
    L += ["", "Cara membaca:",
          "- Baris dengan *73 CT val, TTA nyala* memakai data dan cara uji yang sama, jadi bisa dibandingkan langsung. "
          "Tujuan 3a/3b: melampaui baris batas bawah lengannya (25% atau 10%) dan mendekati baris 100%.",
          "- Baris *pseudo-label* menunjukkan seberapa benar label pengganti yang dipakai untuk melatih 3a/3b "
          "(dibandingkan dengan mask asli CT itu; mask asli hanya dibuka untuk evaluasi ini, tidak untuk melatih "
          "atau memilih CT).",
          "- Lengan 10%: 34 CT berlabel dipilih di dalam 86 CT lengan 25% (`splits/labeled_10.json`), pseudo-label "
          "dibuat oleh model 10% sendiri."]
    if pending:
        L.append(f"- Belum ada hasil: {', '.join('`' + p + '`' for p in pending)} (sedang/akan dilatih).")
    L.append("")

    if "2_25persen" in by and "1b_100persen_500ep" in by and by["2_25persen"]["per_case"] and by["1b_100persen_500ep"]["per_case"]:
        a, b = by["2_25persen"], by["1b_100persen_500ep"]
        L += ["## 25% vs 100%: selisih per CT (73 CT val yang sama)", "",
              "| Region | Dice 25% | Dice 100% | Selisih rata-rata (100% − 25%) | Median selisih | CT 100% lebih baik | "
              "CT 25% lebih baik |", "|---|---|---|---|---|---|---|"]
        for reg, (mean, med, pos, neg, cnt) in paired(a, b).items():
            L.append(f"| {reg} | {fmt(a['dice'][reg])} | {fmt(b['dice'][reg])} | {fmt(mean)} | {fmt(med)} | {pos} | {neg} |")
        L += ["", "Celah 25% → 100% kecil (tumor ±0,016), jadi ruang perbaikan untuk metode semi-supervised di split ini juga kecil.", ""]

    if rep and (pl_dir / "dice_unlabeled.csv").exists():
        L += ["## Kualitas pseudo-label: sebaran Dice per CT (256 CT, model 25%, TTA mati)", "",
              "| Region | Median | CT Dice ≥ 0,9 (bagus) | CT 0,5–0,9 (sedang) | CT < 0,5 (jelek) |", "|---|---|---|---|---|"]
        for k, name in (("dice_KM", "ginjal+massa"), ("dice_M", "massa"), ("dice_T", "tumor")):
            hi, mid, lo, med = dist(pl_dir / "dice_unlabeled.csv", k)
            L.append(f"| {name} | {fmt(med, 3)} | {hi} | {mid} | {lo} |")
        L += ["", f"Skor u sebagai penyaring: Spearman u vs Dice (massa+tumor)/2 = {fmt(rep['unlabeled']['spearman_u_vs_diceMT'], 3)} "
              f"di 256 CT dan {fmt(rep['val']['spearman_u_vs_diceMT'], 3)} di 73 CT val (target rencana ≤ −0,3). "
              f"CT tanpa prediksi tumor sama sekali: {rep['unlabeled']['F_T_nol']} dari 256 (otomatis dibuang di 3b). "
              f"File per CT: `results/2_25persen/{lr.name}/pseudolabel/` (`dice_unlabeled.csv`, `u_unlabeled.csv`, `selected.json`).", ""]

    L += ["## Detail run", "",
          "| Skenario | Kode | Data latih | Status | Durasi | Epoch terbaik (EMA) | Detik/epoch | Folder | W&B |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| `{r['sc']}` | {r['s'] or '–'} | {r['desc']} | {r['status']}"
                 f"{' (' + ' → '.join(r['statuses']) + ')' if len(r['statuses']) > 1 else ''} | {fmt(r['dur_h'], 2)} jam | "
                 f"{r['best_ep'] if r['best_ep'] is not None else '–'} ({fmt(r['best'], 3) if r['best'] else '–'}) | "
                 f"{fmt(r['t_med'], 1) if r['t_med'] else '–'} | `{r['folder']}` | {r['wandb']} |")
    L += ["", "Epoch terbaik = EMA pseudo-Dice tertinggi saat training (dihitung di patch; untuk 3a/3b sebagian patch "
          "val-nya ikut pseudo-label, jadi tidak setara antarskenario). Yang dievaluasi selalu `checkpoint_final`.", ""]
    notes = []
    for r in rows:
        x = []
        if r["nan"]:
            x.append("ada 'nan' di log training")
        if len(r["statuses"]) > 1:
            x.append(f"{len(r['statuses'])} run ({', '.join(r['runs'])}; status {' → '.join(r['statuses'])})")
        if x:
            notes.append(f"- `{r['sc']}`: " + "; ".join(x))
    if notes:
        L += ["Catatan run:", *notes, ""]

    L += ["## Angka referensi luar (knowledge.md §4; split dan data berbeda, bukan perbandingan langsung)", "",
          "| Referensi | ginjal+massa | massa | tumor |", "|---|---|---|---|"]
    L += [f"| {nm} | {fmt(a, 3)} | {fmt(b, 3)} | {fmt(c, 3)} |" for nm, a, b, c in REF]
    (config.RESULTS / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(config.RESULTS / "README.md")


if __name__ == "__main__":
    main()
