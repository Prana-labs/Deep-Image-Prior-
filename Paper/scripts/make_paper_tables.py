"""Tables and the number registry for the research paper (written 2026-11-30).
Reads only saved results: Marmousi2 run summaries/logs (runs/full_20261128), Marmousi2 preprocessing/compatibility
records, the line-32 analysis JSON (metrics/full_20261129_trackA.json / _trackB.json) and the C1 preprocessing record.
Writes Paper/tables/*.md (pandoc pipe tables), Paper/tables/*.csv (editable),
and Paper/tables/NUMBERS.json (every number quoted in the text, with its source).
Means and standard deviations are population statistics (numpy, ddof = 0) over seeds, as in the research report.
Usage: python make_paper_tables.py
"""
import csv
import glob
import json
import os

import numpy as np

SSD = os.environ.get("SEISMIC_DIP_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # portable (submission copy)
M = os.path.join(SSD, "Marmousi2_Research")
L = os.path.join(SSD, "Line32_Research")
OUT = os.path.join(SSD, "Paper", "tables")
os.makedirs(OUT, exist_ok=True)
CONFIGS = ["A1", "A2", "B14", "C", "Dcode", "Dpaper"]
NUM = {}


def reg(key, value, source):
    NUM[key] = dict(value=value, source=source)
    return value


def ms(xs, nd=2):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    if len(xs) == 1:
        return f"{xs[0]:.{nd}f}"
    m, s = float(np.mean(xs)), float(np.std(xs))
    return f"{m:.{nd}f} ± {s:.{nd}f}"


def write(name, header, rows, align=None):
    with open(os.path.join(OUT, name + ".csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    al = align or ["l"] + ["c"] * (len(header) - 1)
    sep = ["|" + "|".join({"l": ":--", "c": ":-:", "r": "--:"}[a] for a in al) + "|"]
    md = ["| " + " | ".join(header) + " |"] + sep + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(os.path.join(OUT, name + ".md"), "w").write("\n".join(md) + "\n")


def at_or_before(arr, t):
    a = arr[: t + 1]
    ok = np.flatnonzero(np.isfinite(a))
    return float(a[ok[-1]]) if len(ok) else None


# ------------------------------------------------------------------ Marmousi2
mr = {}
for d in sorted(glob.glob(os.path.join(M, "runs", "full_20261128", "*_F_*_s*"))):
    key = d.rsplit("_F_", 1)[1]
    cfg, seed = key.rsplit("_s", 1)
    s = json.load(open(os.path.join(d, "summary.json")))
    lg = np.genfromtxt(os.path.join(d, "log.csv"), delimiter=",", names=True)
    t = s["stop_paper_eq8"]["t"]
    mr[key] = dict(cfg=cfg, seed=int(seed), s=s, stop_t=t, stop_psnr=s["stop_paper_eq8"]["psnr"],
                   stop_ssim=at_or_before(lg["ssim_gt"], t - 1) if t else None,
                   code_step=(s["stop_code_eq8"] or {}).get("step"), code_psnr=(s["stop_code_eq8"] or {}).get("psnr"),
                   fbc=[float(lg[f"fbc{b}"][-1]) for b in range(1, 6)], fallbacks=s["n_fallbacks"])
assert len(mr) == 18
src_m = "Marmousi2_Research/runs/full_20261128/*/summary.json and log.csv"
b0 = mr["A1_s0"]["s"]
reg("m_noisy_psnr", b0["input_psnr"], src_m); reg("m_noisy_ssim", b0["input_ssim"], src_m)
reg("m_flat_psnr", b0["flat_grey_psnr"], src_m); reg("m_flat_ssim", b0["flat_grey_ssim"], src_m)
rows = [["Noisy input (baseline)", f"{b0['input_psnr']:.2f}", f"{b0['input_ssim']:.3f}", "–", "–", "–", "–", "–"],
        ["Flat grey 0.5 (baseline)", f"{b0['flat_grey_psnr']:.2f}", f"{b0['flat_grey_ssim']:.3f}", "–", "–", "–", "–", "–"]]
for c in CONFIGS:
    rr = [v for v in mr.values() if v["cfg"] == c]
    fp = [v["s"]["final_psnr"] for v in rr]; fs = [v["s"]["final_ssim"] for v in rr]
    op = [v["s"]["oracle_psnr"] for v in rr]; ot = [v["s"]["oracle_step"] for v in rr]
    sp = [v["stop_psnr"] for v in rr]; ss = [v["stop_ssim"] for v in rr]; st = [v["stop_t"] for v in rr]
    for k_, v_ in (("final_psnr", fp), ("final_ssim", fs), ("oracle_psnr", op), ("oracle_step", ot), ("stop_psnr", sp), ("stop_ssim", ss), ("stop_t", st)):
        reg(f"m_{c}_{k_}", v_, src_m)
    rows.append([c, ms(fp), ms(fs, 3), ms(op), f"{np.mean(ot):.0f}", ", ".join(str(x) for x in st), ms(sp), ms(ss, 3)])
write("T3_marmousi2_results", ["Configuration", "PSNR, step 9,999 (dB)", "SSIM, step 9,999", "Best PSNR (oracle, dB)",
                               "Mean best step", "Eq. (8) stop steps (seeds 0, 1, 2)", "PSNR at Eq. (8) stop (dB)", "SSIM at Eq. (8) stop"], rows)
# seed-wise
rows = []
for c in CONFIGS:
    for sd in (0, 1, 2):
        v = mr[f"{c}_s{sd}"]
        rows.append([c, sd, f"{v['s']['final_psnr']:.2f}", f"{v['s']['final_ssim']:.3f}", f"{v['s']['oracle_psnr']:.2f} @ {v['s']['oracle_step']}",
                     f"{v['stop_t']} ({v['stop_psnr']:.2f})", f"{v['code_step']} ({v['code_psnr']:.2f})", " / ".join(f"{x:.2f}" for x in v["fbc"])])
write("TS1_marmousi2_seedwise", ["Config.", "Seed", "PSNR 9,999", "SSIM 9,999", "Best PSNR @ step", "Paper Eq. (8): t (PSNR)",
                                 "Code rule: step (PSNR)", "FBC bands 1–5, step 9,999"], rows)
fb_m = {c: [float(np.mean([mr[f"{c}_s{sd}"]["fbc"][b] for sd in (0, 1, 2)])) for b in range(5)] for c in CONFIGS}
reg("m_fbc_final_mean", fb_m, src_m)
reg("m_fallbacks", {k: v["fallbacks"] for k, v in mr.items() if v["fallbacks"]}, src_m)
reg("m_code_vs_paper_stop_max_diff", int(max(abs(v["code_step"] - v["stop_t"]) for v in mr.values())), src_m)

# ------------------------------------------------------------------ Line 32 Track A
A = json.load(open(os.path.join(L, "metrics", "full_20261129_trackA.json")))
src_a = "Line32_Research/metrics/full_20261129_trackA.json"
bA = A["baselines"]
rows = [["Noisy input (baseline)", f"{bA['noisy_psnr']:.2f}", f"{bA['noisy_ssim']:.3f}", "–", "–", "–", "–", "–"],
        ["Flat grey 0.5 (baseline)", f"{bA['flat_grey_psnr']:.2f}", f"{bA['flat_grey_ssim']:.3f}", "–", "–", "–", "–", "–"]]
for c in CONFIGS:
    rr = [v for v in A["runs"].values() if v["cfg"] == c]
    st = [v["stop_t"] for v in rr]
    rows.append([c, ms([v["final_psnr"] for v in rr]), ms([v["final_ssim"] for v in rr], 3), ms([v["oracle_psnr"] for v in rr]),
                 f"{np.mean([v['oracle_step'] for v in rr]):.0f}", ", ".join("–" if x is None else str(x) for x in st),
                 ms([v["stop_psnr"] for v in rr]) + ("" if all(x is not None for x in st) or not any(x is not None for x in st)
                                                     else f" (n = {sum(x is not None for x in st)})"),
                 ms([v["stop_ssim"] for v in rr], 3)])
    for k_ in ("final_psnr", "final_ssim", "oracle_psnr", "oracle_step", "stop_t", "stop_psnr", "stop_ssim", "fbc_final"):
        reg(f"a_{c}_{k_}", [v[k_] for v in rr], src_a)
write("T4_line32_trackA_results", ["Configuration", "PSNR, step 4,999 (dB)", "SSIM, step 4,999", "Best PSNR (oracle, dB)", "Mean best step",
                                   "Eq. (8) stop steps (seeds 0, 1)", "PSNR at Eq. (8) stop (dB)", "SSIM at Eq. (8) stop"], rows)
rows = []
for c in CONFIGS:
    for sd in (0, 1):
        v = A["runs"][f"{c}_s{sd}"]
        rows.append([c, sd, f"{v['final_psnr']:.2f}", f"{v['final_ssim']:.3f}", f"{v['oracle_psnr']:.2f} @ {v['oracle_step']}",
                     "did not fire" if v["stop_t"] is None else f"{v['stop_t']} ({v['stop_psnr']:.2f})",
                     "–" if v["stop_code_step"] is None else str(v["stop_code_step"]), " / ".join(f"{x:.2f}" for x in v["fbc_final"])])
write("TS2_line32_trackA_seedwise", ["Config.", "Seed", "PSNR 4,999", "SSIM 4,999", "Best PSNR @ step", "Paper Eq. (8): t (PSNR)",
                                     "Code rule: step", "FBC bands 1–5, step 4,999"], rows)
reg("a_baselines", bA, src_a); reg("a_band_energy", A["reference_band_energy_fraction"], src_a)
reg("a_band_snr_db", A["band_snr_db"], src_a); reg("a_fbc_perfect", A["fbc_of_reference_vs_noisy_target"], src_a)

# ------------------------------------------------------------------ Line 32 Track B
B = json.load(open(os.path.join(L, "metrics", "full_20261129_trackB.json")))
src_b = "Line32_Research/metrics/full_20261129_trackB.json"
rows = []
for c in CONFIGS:
    v = B["by_config"][c]
    f = lambda k, nd=2: f"{v[k][0]:.{nd}f} ± {v[k][1]:.{nd}f}"
    rows.append([c, f("snr_est_db", 1), f("residual_rms_rel"), f("local_rho_mean_abs"), f("resid_acf1_time"), f("resid_acf1_trace"),
                 f("resid_excess_kurtosis"), f("coherence_output", 3), f("coherence_residual"), f("transfer_in_band"), f("transfer_above_band"),
                 ", ".join("–" if x is None else str(x) for x in v["stop_t"])])
    reg(f"b_{c}", v, src_b)
write("T5_line32_trackB_noref", ["Config.", "SNR$_\\mathrm{est}$ (dB)", "Residual RMS / input RMS", "Mean $\\lvert\\rho_\\mathrm{loc}\\rvert$",
                                 "Residual ACF, lag 1 (time)", "Residual ACF, lag 1 (trace)", "Residual excess kurtosis", "Output coherence",
                                 "Residual coherence", "Transfer in band", "Transfer above band", "Eq. (8) stop steps"], rows)
reg("b_input", B["input"], src_b)

# ------------------------------------------------------------------ dataset comparison (records)
pm = json.load(open(os.path.join(M, "dataset", "processed", "preprocessing_record.json")))
pl = json.load(open(os.path.join(L, "dataset", "processed", "C1", "preprocessing_record.json")))
reg("m_preprocessing_record_keys", sorted(pm.keys()), "Marmousi2_Research/dataset/processed/preprocessing_record.json")
reg("l_normalisation", pl["normalisation"], "Line32_Research/dataset/processed/C1/preprocessing_record.json")
reg("l_window_checks", pl["window_checks"], "Line32_Research/dataset/processed/C1/preprocessing_record.json")
reg("l_trackA_noise", pl["trackA_noise"], "Line32_Research/dataset/processed/C1/preprocessing_record.json")
json.dump(NUM, open(os.path.join(OUT, "NUMBERS.json"), "w"), indent=1, default=float)
print("tables:", sorted(f for f in os.listdir(OUT) if f.endswith(".md")))
print(open(os.path.join(OUT, "T3_marmousi2_results.md")).read())
print(open(os.path.join(OUT, "T4_line32_trackA_results.md")).read())
print(json.dumps({k: pl["trackA_noise"][k] for k in list(pl["trackA_noise"])[:12]}, default=str)[:800])
print(list(pm.keys()))
