"""Tables + figures for the full experiment (works on partial results). Reads only saved files.
Writes metrics/full_<id>_results.json and plots/full_<id>/*.png.
Usage: python make_full_figures.py <research_root> <id>
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root, rid = sys.argv[1], sys.argv[2]
RD = os.path.join(root, "runs", f"full_{rid}")
F = os.path.join(root, "plots", f"full_{rid}")
os.makedirs(F, exist_ok=True)
CONFIGS = ["A1", "A2", "B14", "C", "Dcode", "Dpaper"]
DESC = {"A1": "decoder, no controls, bilinear", "A2": "Ulyanov skip net (original DIP settings, EMA, jitter)",
        "B14": "decoder + Lipschitz cap λ=1.4 (code SVD), bilinear", "C": "decoder + Gaussian upsampling (code σ list)",
        "Dcode": "λ=1.8 (SVD) + Gaussian (code σ list)", "Dpaper": "λ=2 (1-step power) + Gaussian σ=0.5 ×5"}
COL = dict(zip(CONFIGS, ["#c0392b", "#7f8c8d", "#e67e22", "#16a085", "#8e44ad", "#2f5d8a"]))

runs = {}
for d in sorted(glob.glob(os.path.join(RD, "*_F_*_s*"))):
    if not os.path.exists(os.path.join(d, "DONE")):
        continue
    key = d.rsplit("_F_", 1)[1]
    cfg, seed = key.rsplit("_s", 1)
    s = json.load(open(os.path.join(d, "summary.json")))
    log = np.loadtxt(os.path.join(d, "log.csv"), delimiter=",", skiprows=1)
    runs[key] = dict(cfg=cfg, seed=int(seed), dir=os.path.relpath(d, root), s=s, log=log)

res = {"id": rid, "n_done": len(runs), "runs": {}, "by_config": {}}
for k, r in runs.items():
    s, log = r["s"], r["log"]
    psnr = log[:, 3] if r["cfg"] != "A2" else log[:, 3]
    st_p, st_c = s["stop_paper_eq8"], s["stop_code_eq8"]
    res["runs"][k] = dict(cfg=r["cfg"], seed=r["seed"], dir=r["dir"], final_psnr=s["final_psnr"], final_ssim=s["final_ssim"],
                          oracle_psnr=s["oracle_psnr"], oracle_step=s["oracle_step"],
                          final_psnr_ema=float(log[-1, 5]) if np.isfinite(log[-1, 5]) else None,
                          stop_paper_t=st_p["t"], stop_paper_psnr=st_p["psnr"], stop_code_step=st_c["step"], stop_code_psnr=st_c["psnr"],
                          psnr_at={str(t): float(psnr[t]) for t in (500, 1000, 2000, 5000) if t < len(psnr)},
                          drop_from_peak_db=float(s["oracle_psnr"] - s["final_psnr"]),
                          fbc_final=[float(v) for v in log[-1, 7:12]], n_nan=s["n_nan"], n_fallbacks=s["n_fallbacks"],
                          s_per_iter=s["s_per_iter_median"], total_minutes=s["total_seconds"] / 60,
                          peak_gpu_GiB=s.get("peak_gpu_mem_GiB_steady"), resumed=s.get("resumed"))
for c in CONFIGS:
    rr = [v for v in res["runs"].values() if v["cfg"] == c]
    if not rr:
        continue
    agg = lambda f: [float(np.mean([f(v) for v in rr])), float(np.std([f(v) for v in rr]))]
    res["by_config"][c] = dict(n=len(rr), desc=DESC[c], final_psnr=agg(lambda v: v["final_psnr"]),
                               oracle_psnr=agg(lambda v: v["oracle_psnr"]), oracle_step=agg(lambda v: v["oracle_step"]),
                               final_ssim=agg(lambda v: v["final_ssim"]), drop=agg(lambda v: v["drop_from_peak_db"]),
                               n_stop_paper=sum(v["stop_paper_t"] is not None for v in rr),
                               stop_paper_t=[v["stop_paper_t"] for v in rr], stop_paper_psnr=[v["stop_paper_psnr"] for v in rr],
                               minutes=agg(lambda v: v["total_minutes"]))
json.dump(res, open(os.path.join(root, "metrics", f"full_{rid}_results.json"), "w"), indent=1)

if runs:
    flat, inp = next(iter(runs.values()))["s"]["flat_grey_psnr"], next(iter(runs.values()))["s"]["input_psnr"]
    fig, ax = plt.subplots(figsize=(12, 5))
    for c in CONFIGS:
        logs = [r["log"] for r in runs.values() if r["cfg"] == c]
        if not logs:
            continue
        P = np.stack([l[:, 3] for l in logs])
        x = logs[0][:, 0]
        ax.plot(x, P.mean(0), color=COL[c], lw=1.4, label=f"{c} (n={len(logs)})")
        if len(logs) > 1:
            ax.fill_between(x, P.min(0), P.max(0), color=COL[c], alpha=0.15)
    ax.axhline(flat, color="k", ls=":", lw=1); ax.text(50, flat + 0.15, f"flat grey {flat:.2f} dB", fontsize=9)
    ax.axhline(inp, color="grey", ls=":", lw=1); ax.text(50, inp + 0.15, f"noisy input {inp:.2f} dB", fontsize=9)
    ax.set_xlabel("step"); ax.set_ylabel("PSNR vs clean (dB)"); ax.legend(ncol=3, fontsize=9)
    ax.set_title("PSNR vs step: mean over completed seeds (band = min–max across seeds)")
    fig.tight_layout(); fig.savefig(os.path.join(F, "01_psnr_curves.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 4.6))
    xs = np.arange(len(CONFIGS))
    for i, c in enumerate(CONFIGS):
        rr = [v for v in res["runs"].values() if v["cfg"] == c]
        for v in rr:
            ax.scatter(i - 0.12, v["oracle_psnr"], color=COL[c], marker="^", s=30)
            ax.scatter(i + 0.12, v["final_psnr"], color=COL[c], marker="o", s=30)
            if v["stop_paper_psnr"] is not None:
                ax.scatter(i, v["stop_paper_psnr"], color="k", marker="x", s=30)
    ax.axhline(flat, color="k", ls=":", lw=1); ax.axhline(inp, color="grey", ls=":", lw=1)
    ax.set_xticks(xs, CONFIGS); ax.set_ylabel("PSNR (dB)")
    ax.set_title("Per seed: ▲ best (oracle) PSNR, ● PSNR at step 9,999, × PSNR at the paper's automatic stop (if it fired)")
    fig.tight_layout(); fig.savefig(os.path.join(F, "02_seedwise_psnr.png"), dpi=120); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True, sharey=True)
    for a, c in zip(axs.ravel(), CONFIGS):
        logs = [r["log"] for r in runs.values() if r["cfg"] == c and r["seed"] == 0] or \
               [r["log"] for r in runs.values() if r["cfg"] == c]
        if logs:
            l = logs[0]
            for b in range(5):
                a.plot(l[:, 0], l[:, 7 + b], color=plt.cm.viridis(b / 5), lw=1, label=f"band {b + 1}")
        a.set_title(f"{c}: {DESC[c]}", fontsize=9)
    axs[0, 0].legend(fontsize=8); axs[1, 1].set_xlabel("step"); axs[0, 0].set_ylabel("FBC"); axs[1, 0].set_ylabel("FBC")
    fig.suptitle("FBC per band (seed 0)"); fig.tight_layout(); fig.savefig(os.path.join(F, "03_fbc_seed0.png"), dpi=110); plt.close(fig)

    fig, axs = plt.subplots(2, 3, figsize=(15, 7.5), sharex=True)
    for a, c in zip(axs.ravel(), CONFIGS):
        logs = [r["log"] for r in runs.values() if r["cfg"] == c and r["seed"] == 0] or \
               [r["log"] for r in runs.values() if r["cfg"] == c]
        if logs:
            r_ = logs[0][:, 14]
            a.semilogy(logs[0][:, 0], np.where(np.isfinite(r_) & (r_ > 0), r_, np.nan), color=COL[c], lw=0.8)
        a.set_title(c, fontsize=10)
    axs[1, 1].set_xlabel("step"); fig.suptitle("Stopping statistic r = B/S (seed 0, log scale)")
    fig.tight_layout(); fig.savefig(os.path.join(F, "04_ratio_seed0.png"), dpi=110); plt.close(fig)

    clean = np.load(os.path.join(root, "dataset/processed/clean_chw3_512_float32.npy"))[0]
    seed0 = [runs[f"{c}_s0"] for c in CONFIGS if f"{c}_s0" in runs]
    if seed0:
        fig, axs = plt.subplots(2, len(seed0) + 1, figsize=(3.2 * (len(seed0) + 1), 6.8))
        axs = np.atleast_2d(axs)
        axs[0, 0].imshow(clean, cmap="gray", vmin=0, vmax=1); axs[0, 0].set_title("clean", fontsize=9)
        axs[1, 0].axis("off"); axs[0, 0].axis("off")
        for j, r in enumerate(seed0, 1):
            ob = np.load(os.path.join(root, r["dir"], "oracle_best.npy"))[0]
            fi = np.load(os.path.join(root, r["dir"], "final.npy"))[0]
            axs[0, j].imshow(ob, cmap="gray", vmin=0, vmax=1)
            axs[0, j].set_title(f"{r['cfg']} best @ {r['s']['oracle_step']} ({r['s']['oracle_psnr']:.2f})", fontsize=8)
            axs[1, j].imshow(fi, cmap="gray", vmin=0, vmax=1)
            axs[1, j].set_title(f"{r['cfg']} step 9,999 ({r['s']['final_psnr']:.2f})", fontsize=8)
            axs[0, j].axis("off"); axs[1, j].axis("off")
        fig.tight_layout(); fig.savefig(os.path.join(F, "05_reconstructions_seed0.png"), dpi=100); plt.close(fig)
print(f"{len(runs)} completed runs; figures in {F}")
