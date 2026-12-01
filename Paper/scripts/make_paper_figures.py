"""Figures for the research paper (written 2026-11-30). Reads only saved experiment files and the
unchanged repository code (kernels, FBC rings, Eq. 8). Writes Paper/figures/*.png (300 dpi) and
Paper/figures/FIGURE_SOURCES.json (source files of every figure). Schematic figures are labelled as schematic.
Measured figures use only logged values. Line-32 result figures are made by Line32_Research/scripts/analyse_line32_full.py
and copied here unchanged; report figures (inspection / Phase 1) are copied unchanged.
Usage: python make_paper_figures.py
"""
import glob
import json
import os
import shutil
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

SSD = os.environ.get("SEISMIC_DIP_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))  # portable (submission copy)
sys.path.insert(0, os.path.join(SSD, "baseline_code_snapshot"))
from dip import metrics, stopping  # noqa: E402

M = os.path.join(SSD, "Marmousi2_Research")
L = os.path.join(SSD, "Line32_Research")
OUT = os.path.join(SSD, "Paper", "figures")
os.makedirs(OUT, exist_ok=True)
CONFIGS = ["A1", "A2", "B14", "C", "Dcode", "Dpaper"]
COL = dict(zip(CONFIGS, ["#c0392b", "#7f8c8d", "#e67e22", "#16a085", "#8e44ad", "#2f5d8a"]))
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
                     "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300, "axes.unicode_minus": False})
W2, W1 = 6.85, 3.3
SRC = {}


def save(fig, name, sources, kind="measured"):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    SRC[name] = dict(kind=kind, sources=sources)


def mruns():
    runs = {}
    for d in sorted(glob.glob(os.path.join(M, "runs", "full_20261128", "*_F_*_s*"))):
        key = d.rsplit("_F_", 1)[1]
        cfg, seed = key.rsplit("_s", 1)
        runs[key] = dict(cfg=cfg, seed=int(seed), dir=d, s=json.load(open(os.path.join(d, "summary.json"))),
                         log=np.genfromtxt(os.path.join(d, "log.csv"), delimiter=",", names=True))
    return runs


R = mruns()
assert len(R) == 18
clean = np.load(os.path.join(M, "dataset", "processed", "clean_chw3_512_float32.npy"))[0].astype(np.float64)
noisy = np.load(os.path.join(M, "dataset", "processed", "noisy_A_gray_repeated_s0_sigma25_chw3.npy"))[0].astype(np.float64)
hwc = lambda g: np.repeat(g[:, :, None], 3, axis=2).astype(np.float32)
fbc_perfect_m = metrics.FBC(hwc(noisy))(hwc(clean))
s0 = R["A1_s0"]["s"]
flat, inp = s0["flat_grey_psnr"], s0["input_psnr"]
msrc = [os.path.relpath(r["dir"], SSD) + "/{log.csv,summary.json}" for r in R.values()]

# ---------------- M1 PSNR curves (Marmousi2)
fig, ax = plt.subplots(figsize=(W2, 2.6))
for c in CONFIGS:
    P = np.stack([r["log"]["psnr_gt"] for r in R.values() if r["cfg"] == c])
    x = np.arange(P.shape[1])
    ax.plot(x, P.mean(0), color=COL[c], lw=1.0, label=c)
    ax.fill_between(x, P.min(0), P.max(0), color=COL[c], alpha=0.18, lw=0)
ax.axhline(flat, color="k", ls=":", lw=0.8); ax.text(9990, flat + 0.2, f"flat grey {flat:.2f} dB", ha="right", fontsize=7)
ax.axhline(inp, color="0.45", ls="--", lw=0.8); ax.text(9990, inp - 0.75, f"noisy input {inp:.2f} dB", ha="right", fontsize=7, color="0.3")
ax.set_xlim(0, 9999); ax.set_ylim(17, 30.5); ax.set_xlabel("Optimization iteration"); ax.set_ylabel("PSNR vs clean (dB)")
ax.legend(ncol=6, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.16)); ax.grid(alpha=0.3, lw=0.4)
save(fig, "M1_marmousi2_psnr_curves.png", msrc)

# ---------------- M2 seed-wise best / final / stop (Marmousi2)
fig, ax = plt.subplots(figsize=(W1, 2.4))
for i, c in enumerate(CONFIGS):
    for r in [r for r in R.values() if r["cfg"] == c]:
        s = r["s"]
        ax.scatter(i - 0.18, s["oracle_psnr"], color=COL[c], marker="^", s=14, lw=0)
        ax.scatter(i + 0.18, s["final_psnr"], color=COL[c], marker="o", s=14, lw=0)
        if s["stop_paper_eq8"]["t"]:
            ax.scatter(i, s["stop_paper_eq8"]["psnr"], color="k", marker="x", s=14, lw=0.8)
ax.axhline(flat, color="k", ls=":", lw=0.8); ax.axhline(inp, color="0.45", ls="--", lw=0.8)
ax.set_xticks(range(6), CONFIGS); ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=0.3, lw=0.4, axis="y")
ax.scatter([], [], color="0.3", marker="^", s=14, label="best (oracle)"); ax.scatter([], [], color="0.3", marker="o", s=14, label="step 9,999")
ax.scatter([], [], color="k", marker="x", s=14, label="Eq. (8) stop"); ax.legend(fontsize=6, loc="lower left", frameon=False)
save(fig, "M2_marmousi2_seedwise.png", msrc)

# ---------------- M3 FBC seed 0 (Marmousi2) with the FBC an exact clean output would score (dotted)
fig, axs = plt.subplots(2, 3, figsize=(W2, 3.6), sharex=True, sharey=True)
for a, c in zip(axs.ravel(), CONFIGS):
    lg = R[f"{c}_s0"]["log"]
    for b in range(5):
        col = plt.cm.copper(0.15 + b * 0.18)
        a.plot(lg["step"], lg[f"fbc{b + 1}"], color=col, lw=0.8, label=f"band {b + 1}")
        a.axhline(fbc_perfect_m[b], color=col, ls=":", lw=0.7)
    a.axvline(R[f"{c}_s0"]["s"]["stop_paper_eq8"]["t"], color="#1fbf4a", lw=1.0)
    a.set_title(c); a.grid(alpha=0.3, lw=0.4); a.set_ylim(0, 1.02)
axs[0, 0].legend(fontsize=6, frameon=False, loc="lower right")
for a in axs[1]: a.set_xlabel("Optimization iteration")
for a in axs[:, 0]: a.set_ylabel(r"FBC $\bar H^{(n)}$")
save(fig, "M3_marmousi2_fbc_seed0.png", [s for s in msrc if "_s0" in s] + ["dataset/processed (clean, noisy A) via dip.metrics.FBC"])

# ---------------- M4 r and Delta r (Marmousi2 seed 0)
fig, axs = plt.subplots(2, 6, figsize=(W2, 2.9), sharex=True)
for j, c in enumerate(CONFIGS):
    lg = R[f"{c}_s0"]["log"]; t = R[f"{c}_s0"]["s"]["stop_paper_eq8"]["t"]
    r_ = lg["ratio"]
    axs[0, j].semilogy(lg["step"], np.where(r_ > 0, r_, np.nan), color=COL[c], lw=0.6)
    dr = stopping.delta_r_paper(r_, 100)
    axs[1, j].semilogy(np.arange(len(dr)), dr, color=COL[c], lw=0.6); axs[1, j].axhline(0.01, color="k", ls="--", lw=0.7)
    for a in axs[:, j]:
        a.axvline(t, color="#1fbf4a", lw=0.9); a.grid(alpha=0.3, lw=0.4)
    axs[0, j].set_title(f"{c} (stop {t})", fontsize=7); axs[1, j].set_xlabel("iteration", fontsize=6.5)
axs[0, 0].set_ylabel(r"$r=\mathcal{B}/\mathcal{S}$"); axs[1, 0].set_ylabel(r"$\Delta r$ (n = 100)")
fig.tight_layout(pad=0.3)
save(fig, "M4_marmousi2_ratio_deltar_seed0.png", [s for s in msrc if "_s0" in s] + ["dip.stopping.delta_r_paper"])

# ---------------- M5 reconstructions seed 0 (Marmousi2)
fig, axs = plt.subplots(2, 7, figsize=(W2, 2.55))
axs[0, 0].imshow(clean, cmap="gray", vmin=0, vmax=1); axs[0, 0].set_title("(a) clean", fontsize=6.5)
axs[1, 0].imshow(noisy, cmap="gray", vmin=0, vmax=1); axs[1, 0].set_title(f"(b) noisy {inp:.2f} dB", fontsize=6.5)
for j, c in enumerate(CONFIGS, 1):
    r = R[f"{c}_s0"]
    axs[0, j].imshow(np.load(os.path.join(r["dir"], "oracle_best.npy"))[0], cmap="gray", vmin=0, vmax=1)
    axs[0, j].set_title(f"{c} best @{r['s']['oracle_step']}\n{r['s']['oracle_psnr']:.2f} dB", fontsize=6)
    axs[1, j].imshow(np.load(os.path.join(r["dir"], "final.npy"))[0], cmap="gray", vmin=0, vmax=1)
    axs[1, j].set_title(f"{c} step 9,999\n{r['s']['final_psnr']:.2f} dB", fontsize=6)
for a in axs.ravel(): a.axis("off")
fig.tight_layout(pad=0.3)
save(fig, "M5_marmousi2_reconstructions_seed0.png", [s for s in msrc if "_s0" in s] + ["*/oracle_best.npy, */final.npy"])

# ---------------- M6 zoom (Marmousi2, upper-left 192 x 192)
sl = (slice(0, 192), slice(0, 192))
pz = [("clean", clean), ("noisy input", noisy), ("A2 best (oracle)", np.load(os.path.join(R["A2_s0"]["dir"], "oracle_best.npy"))[0]),
      ("B14 step 9,999", np.load(os.path.join(R["B14_s0"]["dir"], "final.npy"))[0]),
      ("Dpaper step 9,999", np.load(os.path.join(R["Dpaper_s0"]["dir"], "final.npy"))[0]),
      ("A1 step 9,999", np.load(os.path.join(R["A1_s0"]["dir"], "final.npy"))[0])]
fig, axs = plt.subplots(1, 6, figsize=(W2, 1.45))
for i, (a, (t_, im)) in enumerate(zip(axs, pz)):
    a.imshow(im[sl], cmap="gray", vmin=0, vmax=1); a.set_title(f"({'abcdef'[i]}) {t_}", fontsize=6.5); a.axis("off")
fig.tight_layout(pad=0.2)
save(fig, "M6_marmousi2_zoom_seed0.png", ["A2_s0, B14_s0, Dpaper_s0, A1_s0 arrays; dataset/processed clean, noisy A"])

# ---------------- C1 Lipschitz cap: raw vs applied spectral norm, Dpaper s0 (Marmousi2) and B14 s0 (Marmousi2)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.2), sharey=True)
for a, key, lam in ((axs[0], "B14_s0", 1.4), (axs[1], "Dpaper_s0", 2.0)):
    sn = np.genfromtxt(os.path.join(R[key]["dir"], "spectral_norms.csv"), delimiter=",", names=True)
    raw = [n for n in sn.dtype.names if n.endswith("sigma_raw")]
    eff = [n for n in sn.dtype.names if n.endswith("sigma_effective")]
    for i, (nr, ne) in enumerate(zip(raw, eff)):
        cc = plt.cm.viridis(i / 11)
        a.plot(sn["step"], sn[nr], color=cc, lw=0.7, ls="--")
        a.plot(sn["step"], sn[ne], color=cc, lw=0.9)
    a.axhline(lam, color="k", lw=0.8, ls=":"); a.set_yscale("log"); a.grid(alpha=0.3, lw=0.4)
    a.set_title(f"{key.split('_')[0]} ($\\lambda$ = {lam}, {'exact SVD' if key.startswith('B14') else '1-step power iteration'})")
    a.set_xlabel("Optimization iteration")
axs[0].set_ylabel(r"spectral norm of reshaped kernel")
axs[0].plot([], [], "k--", lw=0.7, label=r"$\|w\|_{sn}$ of the stored weight $\bar w$")
axs[0].plot([], [], "k-", lw=0.9, label=r"norm of the applied weight $w/\max(1,\|w\|_{sn}/\lambda)$")
axs[0].legend(fontsize=6, frameon=False, loc="upper left")
fig.tight_layout(pad=0.3)
save(fig, "C1_lipschitz_spectral_norms.png", [os.path.relpath(R[k]["dir"], SSD) + "/spectral_norms.csv" for k in ("B14_s0", "Dpaper_s0")])

# ---------------- C2 Gaussian upsampling: kernels of the repository and their frequency response
shi_common = __import__("dip.orig", fromlist=["shi_common"]).shi_common()
w = np.linspace(0, np.pi, 512)
fig, axs = plt.subplots(1, 2, figsize=(W2, 2.1), gridspec_kw=dict(width_ratios=[1, 2.2]))
for sg, ls in ((0.1, ":"), (0.5, "-"), (1.0, "--")):
    k = shi_common.get_kernel(kernel_width=5, sigma=sg)
    m = k.sum(0)                         # separable marginal (rows of the 5x5 kernel summed)
    H = np.abs(np.sum(m[None, :] * np.exp(-1j * w[:, None] * (np.arange(5) - 2)[None, :]), 1))
    axs[1].plot(w / np.pi, H / H[0], ls=ls, color="k", lw=1.0, label=fr"$\sigma$ = {sg}")
    axs[0].plot(np.arange(5) - 2, m, ls=ls, marker="o", ms=2.5, color="k", lw=0.9)
axs[1].axvspan(0.5, 1.0, color="#f6c7b6", alpha=0.6, lw=0)
axs[1].text(0.75, 0.9, "band of the image replica\ncreated by zero insertion ($\\uparrow_2$)", ha="center", fontsize=6.5)
axs[1].set_xlabel(r"normalised frequency $\omega/\pi$ (output grid)"); axs[1].set_ylabel(r"$|F(G_\sigma)|$ / DC gain")
axs[1].legend(frameon=False, fontsize=7, loc="lower left"); axs[1].grid(alpha=0.3, lw=0.4); axs[1].set_xlim(0, 1)
axs[0].set_xlabel("tap (output pixels)"); axs[0].set_ylabel("1-D marginal of $G_\\sigma$"); axs[0].grid(alpha=0.3, lw=0.4)
fig.tight_layout(pad=0.3)
save(fig, "C2_gaussian_upsampling_response.png", ["original_repo/code/models/common.py:get_kernel (via baseline_code_snapshot/dip/orig.py)"],
     kind="computed from repository kernels")

# ---------------- P1 FBC rings on the spectra of both datasets
ref32 = np.load(os.path.join(L, "dataset", "processed", "C1", "reference_chw3_512_float32.npy"))[0].astype(np.float64)
fb = metrics.FBC(hwc(clean))
ring = np.zeros(512 * 512)
for b, idx in enumerate(fb.band_idx):
    ring[idx] = b + 1
ring = ring.reshape(512, 512)
fig, axs = plt.subplots(1, 3, figsize=(W2, 2.25))
for a, (t_, im) in zip(axs[:2], (("(a) Marmousi2 clean crop", clean), ("(b) Line 32 crop C1", ref32))):
    S = 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft2(im - im.mean()))) + 1e-6)
    a.imshow(S, cmap="gray", vmin=S.max() - 70, vmax=S.max()); a.contour(ring, levels=[1.5, 2.5, 3.5, 4.5], colors="#ff8a3d", linewidths=0.6)
    a.set_title(t_, fontsize=7); a.axis("off")
cm = matplotlib.colors.ListedColormap(["#d9d9d9", "#08306b", "#2171b5", "#6baed6", "#9ecae1", "#deebf7"])
axs[2].imshow(ring, cmap=cm, vmin=0, vmax=5); axs[2].axis("off"); axs[2].set_title("(c) rings $B_1$ to $B_5$ (grey: unused)", fontsize=7)
for b, rad in enumerate(fb.radii):
    axs[2].text(256 + (rad - 0.5 * (fb.radii[b] - (fb.radii[b - 1] if b else 0))) * 0.707, 256 - (rad - 0.5 * (fb.radii[b] - (fb.radii[b - 1] if b else 0))) * 0.707,
                f"{b + 1}", color="w" if b < 2 else "k", fontsize=7, ha="center", va="center")
fig.tight_layout(pad=0.3)
save(fig, "P1_fbc_rings_spectra.png", ["dip.metrics.FBC ring construction (size 0.2)", "Marmousi2 clean crop", "Line32 C1 reference"],
     kind="computed from data and the repository ring definition")

# ---------------- S1 framework (schematic) and S2 decoder (schematic)
def fix(t):
    """Unicode symbols outside math mode -> mathtext (cmr10 lacks these glyphs)."""
    for a, b in (("→", r"$\rightarrow$"), ("×", r"$\times$"), ("·", r"$\cdot$"), ("σ", r"$\sigma$"), ("λ", r"$\lambda$")):
        t = t.replace(a, b)
    return t


def box(ax, x, y, w, h, txt, fc, fs=7, ec="k", lw=0.8):
    txt = fix(txt)
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.01,rounding_size=0.02", fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs)


def arrow(ax, p, q, ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=8, lw=0.8, color="k", ls=ls))


fig, ax = plt.subplots(figsize=(W2, 2.6)); ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.01, 0.66, 0.13, 0.24, "fixed input $z$\n$32\\times16\\times16$", "#eeeeee")
box(ax, 0.20, 0.66, 0.20, 0.24, "decoder $f_\\theta$\nPillar 2: $\\lambda$-capped conv.\n+ Gaussian up-sampling ($\\sigma$)", "#fde2c7")
box(ax, 0.46, 0.66, 0.14, 0.24, "output\n$f_{\\theta^{(t)}}(z)$", "#eeeeee")
box(ax, 0.66, 0.66, 0.15, 0.24, "loss\n$\\|f_\\theta(z)-y_0\\|_2^2$\nAdam step", "#eeeeee")
box(ax, 0.86, 0.66, 0.13, 0.24, "target $y_0$\n(noisy crop or\nfield data)", "#eeeeee")
box(ax, 0.30, 0.04, 0.30, 0.30, "Pillar 1: measure\nFBC $\\bar H^{(n)}_{\\theta^{(t)}}$, $n=1,\\ldots,5$\n(diagnostic only; logged)", "#d6e6f5")
box(ax, 0.66, 0.04, 0.32, 0.30, "Pillar 3: stop\n$r=\\mathcal{B}/\\mathcal{S}$, $\\Delta r(t)<\\epsilon$ (Eq. 8)\n$n=100$, $\\epsilon=0.01$; uses output only", "#dcefdc")
arrow(ax, (0.14, 0.78), (0.20, 0.78)); arrow(ax, (0.40, 0.78), (0.46, 0.78)); arrow(ax, (0.60, 0.78), (0.66, 0.78))
arrow(ax, (0.86, 0.78), (0.81, 0.78))
gc = "#b5541c"
ax.plot([0.735, 0.735, 0.30], [0.66, 0.52, 0.52], color=gc, lw=0.8)
ax.add_patch(FancyArrowPatch((0.30, 0.52), (0.30, 0.66), arrowstyle="-|>", mutation_scale=8, lw=0.8, color=gc))
ax.text(0.515, 0.535, r"gradient $\nabla_\theta$ (updates $\theta$ only)", fontsize=6.5, ha="center", va="bottom", color=gc)
arrow(ax, (0.51, 0.66), (0.45, 0.34)); arrow(ax, (0.56, 0.66), (0.80, 0.34))
ax.text(0.00, 0.19, "Schematic (conceptual).\nIn this study FBC and $\\Delta r$ were\nlogged at every step and Eq. (8)\nwas evaluated after the run;\nneither feeds back into training.", fontsize=6.3, va="center")
save(fig, "S1_framework_schematic.png", ["seismic_dip/seismic_runner.py; baseline_code_snapshot/dip/stopping.py"], kind="schematic")

fig, ax = plt.subplots(figsize=(W2, 3.0)); ax.set_xlim(-0.01, 1.01); ax.set_ylim(0, 1); ax.axis("off")
sizes = ["16", "32", "64", "128", "256", "512"]
box(ax, 0.00, 0.68, 0.12, 0.22, "input $z$\n$32\\times16^2$", "#eeeeee", fs=6.5)
box(ax, 0.16, 0.68, 0.18, 0.22, "head block\n2 × conv 3×3 (LN, λ)\n+ BN$_\\mu$ + LeakyReLU\n$128\\times16^2$", "#fde2c7", fs=6.2)
arrow(ax, (0.12, 0.79), (0.16, 0.79))
pos = [(0.38, 0.68), (0.62, 0.68), (0.00, 0.32), (0.24, 0.32), (0.48, 0.32)]
for i, (x0, y0) in enumerate(pos):
    box(ax, x0, y0, 0.20, 0.22, f"stage {i + 1}\nup ×2: $G_{{\\sigma_{i + 1}}}$ or bilinear\n2 × conv 3×3 (LN, λ)\n+ BN$_\\mu$ + LeakyReLU\n$128\\times{sizes[i + 1]}^2$", "#f4dccf", fs=6.2)
arrow(ax, (0.34, 0.79), (0.38, 0.79)); arrow(ax, (0.58, 0.79), (0.62, 0.79))
ax.plot([0.82, 0.86, 0.86, 0.10, 0.10], [0.79, 0.79, 0.61, 0.61, 0.57], color="k", lw=0.8)
ax.add_patch(FancyArrowPatch((0.10, 0.58), (0.10, 0.54), arrowstyle="-|>", mutation_scale=8, lw=0.8, color="k"))
arrow(ax, (0.20, 0.43), (0.24, 0.43)); arrow(ax, (0.44, 0.43), (0.48, 0.43))
box(ax, 0.72, 0.32, 0.17, 0.22, "output head\nconv 1×1 (no λ)\n+ sigmoid\n$3\\times512^2$", "#eeeeee", fs=6.2)
arrow(ax, (0.68, 0.43), (0.72, 0.43))
ax.text(0.005, 0.20, fix("Decoder of Shi et al. (models/decoder.py, used unchanged): 12 Lipschitz-capped 3×3 convolutions with 128 channels, "
        "reflection padding, mean-only batch normalisation (BN$_\\mu$), LeakyReLU; 1,662,339 trainable parameters.\n"
        "Configurations: A1 λ = 0, bilinear · B14 λ = 1.4, bilinear · C λ = 0, σ = (0.1, 0.1, 0.1, 0.5, 0.5) · Dcode λ = 1.8, same σ list "
        "(exact SVD norm) · Dpaper λ = 2, σ = 0.5 in all five stages, 1-step power-iteration norm. Schematic."), fontsize=5.8, va="top", wrap=True)
save(fig, "S2_decoder_schematic.png", ["original_repo/code/models/decoder.py, common.py; baseline_code_snapshot/configs/*.yaml; summary.json n_params"],
     kind="schematic")

# ---------------- copies: Line-32 analysis figures and report figures (unchanged)
for f in sorted(glob.glob(os.path.join(L, "plots", "full_20261129", "*.png"))):
    shutil.copy2(f, os.path.join(OUT, "L32_" + os.path.basename(f)))
    SRC["L32_" + os.path.basename(f)] = dict(kind="measured (copied unchanged)", sources=[os.path.relpath(f, SSD), "Line32_Research/scripts/analyse_line32_full.py"])
for src, dst in ((os.path.join(M, "plots", "phase1_data", "01_full_section_with_crop.png"), "R1_marmousi2_section_crop.png"),
                 (os.path.join(L, "inspection", "quicklook_CSDS32_1.png"), "R2_line32_quicklook.png"),
                 (os.path.join(L, "inspection", "crop_candidates.png"), "R3_line32_crop_candidates.png"),
                 (os.path.join(L, "inspection", "C1_inputs.png"), "R4_line32_C1_inputs.png"),
                 (os.path.join(M, "plots", "phase1_data", "02_clean_noisy_noise.png"), "R5_marmousi2_clean_noisy_noise.png")):
    shutil.copy2(src, os.path.join(OUT, dst))
    SRC[dst] = dict(kind="report figure (copied unchanged)", sources=[os.path.relpath(src, SSD)])
SRC["_fbc_perfect_marmousi2"] = [float(v) for v in fbc_perfect_m]
json.dump(SRC, open(os.path.join(OUT, "FIGURE_SOURCES.json"), "w"), indent=1)
print(len([k for k in SRC if not k.startswith("_")]), "figures;", [round(v, 3) for v in fbc_perfect_m])
