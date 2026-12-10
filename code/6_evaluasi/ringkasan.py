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


def main():
    rows = [r for r in (scenario_row(sc) for sc in config.SCENARIOS) if r]
    L = ["# Ringkasan hasil", "",
         f"Dibuat otomatis oleh `code/6_evaluasi/ringkasan.py` ({datetime.now():%Y-%m-%d %H:%M}). Jangan diedit manual.",
         "", "Dice = Dice validasi nnU-Net di **73 CT val** (split `splits/split.json`, TTA nyala, `checkpoint_final`), "
         "region-based: ginjal+massa = label {1,2,3}, massa = {2,3}, tumor = {2}. Data test belum disentuh.", "",
         "## Skenario", "",
         "| Skenario | Kode | Data latih | Status | Durasi | Dice ginjal+massa | Dice massa | Dice tumor | Rata-rata | "
         "Epoch terbaik (EMA) | Detik/epoch (median) | Folder | W&B |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        d = r["dice"]
        L.append(f"| `{r['sc']}` | {r['s'] or '–'} | {r['desc']} | {r['status']}"
                 f"{' (' + ' → '.join(r['statuses']) + ')' if len(r['statuses']) > 1 else ''} | {fmt(r['dur_h'], 2)} jam | "
                 + " | ".join(fmt(d[k]) if k in d else "–" for k in ("ginjal+massa", "massa", "tumor", "rata-rata"))
                 + f" | {r['best_ep'] if r['best_ep'] is not None else '–'} ({fmt(r['best'], 3) if r['best'] else '–'}) | "
                 f"{fmt(r['t_med'], 1) if r['t_med'] else '–'} | `{r['folder']}` | {r['wandb']} |")
    L += ["", "Epoch terbaik = epoch dengan EMA pseudo-Dice tertinggi selama training (patch, bukan CT utuh); "
          "model yang dievaluasi tetap `checkpoint_final` (epoch terakhir).", ""]
    by = {r["sc"]: r for r in rows}
    if "2_25persen" in by and "1b_100persen_500ep" in by and by["2_25persen"]["per_case"] and by["1b_100persen_500ep"]["per_case"]:
        a, b = by["2_25persen"], by["1b_100persen_500ep"]
        L += ["## 25% vs 100% label (500 epoch), per CT di 73 CT val yang sama", "",
              "| Region | Dice 25% | Dice 100% | Selisih rata-rata (100% − 25%) | Median selisih | CT 100% lebih baik | "
              "CT 25% lebih baik | n |", "|---|---|---|---|---|---|---|---|"]
        for reg, (mean, med, pos, neg, n) in paired(a, b).items():
            L.append(f"| {reg} | {fmt(a['dice'][reg])} | {fmt(b['dice'][reg])} | {fmt(mean)} | {fmt(med)} | {pos} | {neg} | {n} |")
        L.append("")
    rep = None
    lr = runlog.latest_run("2_25persen")
    if lr and (lr / "pseudolabel" / "report.json").exists():
        rep = json.loads((lr / "pseudolabel" / "report.json").read_text())
    if rep:
        L += ["## Pseudo-label dari model 25% (TTA mati)", "",
              "Prediksi model `2_25persen` dibandingkan dengan mask asli KiTS23 (mask 256 CT tanpa label hanya dipakai "
              "untuk evaluasi ini, tidak untuk melatih atau memilih). Skor u = ketidakpastian (knowledge.md §3.5); "
              "Spearman negatif = skor u kecil ↔ Dice tinggi (harapan ρ ≤ −0,3).", "",
              "| Bagian | n | Dice ginjal+massa | Dice massa | Dice tumor | Spearman u vs Dice (massa+tumor)/2 | p | F_T = 0 |",
              "|---|---|---|---|---|---|---|---|"]
        for part, v in rep.items():
            dm = v["dice_mean"]
            L.append(f"| {part} | {v['n']} | {fmt(dm['dice_KM'])} | {fmt(dm['dice_M'])} | {fmt(dm['dice_T'])} | "
                     f"{fmt(v['spearman_u_vs_diceMT'], 3)} | {v['p']} | {v['F_T_nol']} |")
        u = rep.get("unlabeled", {})
        if "selected" in u:
            L += ["", "| 256 CT tanpa label | Dice ginjal+massa | Dice massa | Dice tumor |", "|---|---|---|---|"]
            for g, name in (("selected", "128 terpilih (u terkecil, dipakai 3b)"), ("discarded", "128 terbuang")):
                L.append(f"| {name} | " + " | ".join(fmt(u[g][k]) for k in ("dice_KM", "dice_M", "dice_T")) + " |")
        L.append("")
    L += ["## Angka referensi (knowledge.md §4; split dan data berbeda, bukan perbandingan langsung)", "",
          "| Referensi | ginjal+massa | massa | tumor |", "|---|---|---|---|"]
    L += [f"| {n} | {fmt(a, 3)} | {fmt(b, 3)} | {fmt(c, 3)} |" for n, a, b, c in REF]
    L += ["", "## Keanehan per skenario", ""]
    for r in rows:
        notes = []
        if r["nan"]:
            notes.append("ada 'nan' di log training")
        if len(r["statuses"]) > 1:
            notes.append(f"{len(r['statuses'])} run ({', '.join(r['runs'])}; status {' → '.join(r['statuses'])})")
        L.append(f"- `{r['sc']}`: " + ("; ".join(notes) if notes else "tidak ada NaN; satu run"))
    (config.RESULTS / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print(config.RESULTS / "README.md")


if __name__ == "__main__":
    main()
