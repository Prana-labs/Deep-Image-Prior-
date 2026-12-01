"""Part B analysis of the line-32 full runs (id 20261129). Reads only saved files:
the sealed run folders (read-only) and the processed C1 inputs. Writes:
  Line32_Research/metrics/full_<id>_trackA.json   (Track A: controlled Gaussian noise; PSNR/SSIM vs the reference crop)
  Line32_Research/metrics/full_<id>_trackB.json   (Track B: original field data; NO PSNR/SSIM quality claim)
  Line32_Research/plots/full_<id>/A*.png, B*.png  (tracks never share a figure or a table)
Track A and Track B are analysed by separate functions and written to separate files.

Track B measures (defined here; amplitudes are zero-centred: a = value - 0.5, since 0.5 encodes zero amplitude):
  x = field crop (network target), o = output at the last step (4,999), e = x - o (removed residual).
  SNR_est   = 10 log10( sum a(o)^2 / sum e^2 )                 estimate only, for comparing configurations
  rho       = Pearson correlation of a(o) and e over the crop   (0: residual unrelated to the output)
  local rho = Pearson correlation of a(o) and e in 31x31 windows; reported as mean |rho_loc| and the area fraction
              with |rho_loc| > 0.3 (where output-like structure leaks into the residual)
  whiteness = normalised autocorrelation of e at lag 1 along time and along traces (0 for white noise)
  kurtosis  = excess kurtosis of e (0 for Gaussian)
  coherence = mean Pearson correlation of adjacent traces in 64-sample windows (step 32), for x, o and e
  spectra   = mean amplitude spectrum along time (per trace, demeaned), f = k / (512 * 4 ms);
              signal band = frequencies where the input spectrum is >= 0.5 of its maximum (-6 dB);
              transfer = mean A_o/A_x inside the band and above it
Usage: python analyse_line32_full.py <id>
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter
from scipy.stats import kurtosis

RID = sys.argv[1]
# Portable paths : repository root, overridable with SEISMIC_DIP_ROOT; run folders are read from
# Line32_Research/runs/ (override with LINE32_RUNS).
SSD = os.environ.get("SEISMIC_DIP_ROOT", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
SHM = os.environ.get("LINE32_RUNS", os.path.join(SSD, "Line32_Research", "runs"))
L = os.path.join(SSD, "Line32_Research")
sys.path.insert(0, os.path.join(SSD, "baseline_code_snapshot"))
from dip import metrics  # noqa: E402  (unchanged metric code: FBC, PSNR, SSIM)

PROC = os.path.join(L, "dataset", "processed", "C1")
OUT_M = os.path.join(L, "metrics")
OUT_F = os.path.join(L, "plots", f"full_{RID}")
os.makedirs(OUT_M, exist_ok=True)
os.makedirs(OUT_F, exist_ok=True)
CONFIGS = ["A1", "A2", "B14", "C", "Dcode", "Dpaper"]
COL = dict(zip(CONFIGS, ["#c0392b", "#7f8c8d", "#e67e22", "#16a085", "#8e44ad", "#2f5d8a"]))
DT = 0.004
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10", "DejaVu Serif"], "axes.formatter.use_mathtext": True,
                     "mathtext.fontset": "cm", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "savefig.dpi": 300, "axes.unicode_minus": False})
W2, W1 = 6.85, 3.3  # two-column and one-column figure widths (inches)

ref = np.load(os.path.join(PROC, "reference_chw3_512_float32.npy"))[0].astype(np.float64)
noisy = np.load(os.path.join(PROC, "trackA_noisy_gray_repeated_s0_sigma25_chw3.npy"))[0].astype(np.float64)
hwc = lambda g: np.repeat(g[:, :, None], 3, axis=2).astype(np.float32)


def load(track):
    runs = {}
    for d in sorted(glob.glob(os.path.join(SHM, f"line32C1_{track}_full_{RID}", "*_F_*"))):
        if not os.path.exists(os.path.join(d, "SHA256SUMS")):
            raise SystemExit(f"not sealed: {d}")
        key = d.rsplit("_F_", 1)[1].split("_", 1)[1]
        cfg, seed = key.rsplit("_s", 1)
        log = np.genfromtxt(os.path.join(d, "log.csv"), delimiter=",", names=True)
        runs[key] = dict(cfg=cfg, seed=int(seed), dir=d, s=json.load(open(os.path.join(d, "summary.json"))), log=log,
                         final=np.load(os.path.join(d, "final.npy"))[0].astype(np.float64))
    return runs


def at_or_before(arr, t):
    """Last finite value of arr at index <= t (SSIM is logged every 10 steps)."""
    a = arr[: t + 1]
    ok = np.flatnonzero(np.isfinite(a))
    return (float(a[ok[-1]]), int(ok[-1])) if len(ok) else (None, None)


def ms(xs):
    xs = [x for x in xs if x is not None]
    return [float(np.mean(xs)), float(np.std(xs)), len(xs)] if xs else None


def band_masks(shape):
    """Same ring construction as metrics.FBC (size 0.2): returns the 5 index sets."""
    return metrics.FBC(hwc(ref)).band_idx


# ----------------------------------------------------------------------------------------------- Track A
def track_a():
    runs = load("trackA")
    s0 = next(iter(runs.values()))["s"]
    fbc_perfect = metrics.FBC(hwc(noisy))(hwc(ref))          # FBC an output equal to the reference would score
    F = np.abs(np.fft.fftshift(np.fft.fft2(ref - ref.mean()))) ** 2
    idx = band_masks(ref.shape)
    tot = sum(F.ravel()[i].sum() for i in idx)
    energy = [float(F.ravel()[i].sum() / tot) for i in idx]
    Fn = np.abs(np.fft.fftshift(np.fft.fft2(noisy - ref))) ** 2
    band_snr = [float(10 * np.log10(F.ravel()[i].sum() / Fn.ravel()[i].sum())) for i in idx]
    res = dict(id=RID, track="A (controlled Gaussian noise, sigma = 25/255, one realisation, seed 0)", steps=5000, seeds=[0, 1],
               baselines=dict(noisy_psnr=s0["input_psnr"], noisy_ssim=s0["input_ssim"], flat_grey_psnr=s0["flat_grey_psnr"],
                              flat_grey_ssim=s0["flat_grey_ssim"]),
               reference_band_energy_fraction=energy, band_snr_db=band_snr, fbc_of_reference_vs_noisy_target=fbc_perfect,
               runs={}, by_config={})
    for k, r in runs.items():
        s, lg = r["s"], r["log"]
        st = s["stop_paper_eq8"]
        t = st["t"]
        ssim_stop = at_or_before(lg["ssim_gt"], t - 1)[0] if t else None
        res["runs"][k] = dict(cfg=r["cfg"], seed=r["seed"], run=os.path.basename(r["dir"]),
                              final_psnr=s["final_psnr"], final_ssim=s["final_ssim"], oracle_psnr=s["oracle_psnr"], oracle_step=s["oracle_step"],
                              drop_db=s["oracle_psnr"] - s["final_psnr"], stop_t=t, stop_psnr=st["psnr"], stop_ssim=ssim_stop,
                              stop_code_step=(s["stop_code_eq8"] or {}).get("step"),
                              fbc_final=[float(lg[f"fbc{b}"][-1]) for b in range(1, 6)],
                              fbc_at_oracle=[float(lg[f"fbc{b}"][s["oracle_step"]]) for b in range(1, 6)],
                              n_fallbacks=s["n_fallbacks"], n_nan=s["n_nan"], n_params=s["n_params"],
                              final_psnr_ema=(float(lg["psnr_gt_ema"][-1]) if np.isfinite(lg["psnr_gt_ema"][-1]) else None))
    for c in CONFIGS:
        rr = [v for v in res["runs"].values() if v["cfg"] == c]
        res["by_config"][c] = dict(n=len(rr), final_psnr=ms([v["final_psnr"] for v in rr]), final_ssim=ms([v["final_ssim"] for v in rr]),
                                   oracle_psnr=ms([v["oracle_psnr"] for v in rr]), oracle_step=ms([v["oracle_step"] for v in rr]),
                                   drop_db=ms([v["drop_db"] for v in rr]), stop_fired=sum(v["stop_t"] is not None for v in rr),
                                   stop_t=[v["stop_t"] for v in rr], stop_psnr=ms([v["stop_psnr"] for v in rr]),
                                   stop_ssim=ms([v["stop_ssim"] for v in rr]),
                                   fbc_final=[float(np.mean([v["fbc_final"][b] for v in rr])) for b in range(5)])
    res["std_note"] = "mean and population std (ddof = 0) over seeds 0 and 1; with 2 seeds the std equals half the difference"
    json.dump(res, open(os.path.join(OUT_M, f"full_{RID}_trackA.json"), "w"), indent=1)

    b = res["baselines"]
    # A1: PSNR vs step
    fig, ax = plt.subplots(figsize=(W2, 2.6))
    for c in CONFIGS:
        P = np.stack([r["log"]["psnr_gt"] for r in runs.values() if r["cfg"] == c])
        x = np.arange(P.shape[1])
        ax.plot(x, P.mean(0), color=COL[c], lw=1.0, label=c)
        ax.fill_between(x, P.min(0), P.max(0), color=COL[c], alpha=0.18, lw=0)
    ax.axhline(b["flat_grey_psnr"], color="k", ls=":", lw=0.8)
    ax.text(4990, b["flat_grey_psnr"] - 0.55, f"flat grey {b['flat_grey_psnr']:.2f} dB", ha="right", fontsize=7)
    ax.axhline(b["noisy_psnr"], color="0.45", ls="--", lw=0.8)
    ax.text(4990, b["noisy_psnr"] - 0.55, f"noisy input {b['noisy_psnr']:.2f} dB", ha="right", fontsize=7, color="0.3")
    ax.set_xlim(0, 4999); ax.set_ylim(16, 28); ax.set_xlabel("Optimization iteration"); ax.set_ylabel("PSNR vs reference (dB)")
    ax.legend(ncol=6, loc="upper center", frameon=False, bbox_to_anchor=(0.5, 1.16)); ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_F, "A1_psnr_curves.png")); plt.close(fig)
    # A2: per-seed best / final / stop PSNR
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    for i, c in enumerate(CONFIGS):
        for v in [v for v in res["runs"].values() if v["cfg"] == c]:
            ax.scatter(i - 0.18, v["oracle_psnr"], color=COL[c], marker="^", s=14, lw=0)
            ax.scatter(i + 0.18, v["final_psnr"], color=COL[c], marker="o", s=14, lw=0)
            if v["stop_psnr"] is not None:
                ax.scatter(i, v["stop_psnr"], color="k", marker="x", s=14, lw=0.8)
    ax.axhline(b["flat_grey_psnr"], color="k", ls=":", lw=0.8); ax.axhline(b["noisy_psnr"], color="0.45", ls="--", lw=0.8)
    ax.set_xticks(range(len(CONFIGS)), CONFIGS); ax.set_ylabel("PSNR (dB)"); ax.grid(alpha=0.3, lw=0.4, axis="y")
    ax.scatter([], [], color="0.3", marker="^", s=14, label="best (oracle)"); ax.scatter([], [], color="0.3", marker="o", s=14, label="step 4,999")
    ax.scatter([], [], color="k", marker="x", s=14, label="Eq. (8) stop"); ax.legend(fontsize=6, loc="lower left", frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_F, "A2_seedwise_psnr.png")); plt.close(fig)
    # A3: FBC per band, seed 0
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.6), sharex=True, sharey=True)
    for a, c in zip(axs.ravel(), CONFIGS):
        lg = runs[f"{c}_s0"]["log"]
        for bb in range(5):
            a.plot(lg["step"], lg[f"fbc{bb + 1}"], color=plt.cm.copper(0.15 + bb * 0.18), lw=0.8, label=f"band {bb + 1}")
            a.axhline(fbc_perfect[bb], color=plt.cm.copper(0.15 + bb * 0.18), ls=":", lw=0.7)
        st = runs[f"{c}_s0"]["s"]["stop_paper_eq8"]["t"]
        if st:
            a.axvline(st, color="#1fbf4a", lw=1.0)
        a.set_title(c); a.grid(alpha=0.3, lw=0.4); a.set_ylim(0, 1.02)
    axs[0, 0].legend(fontsize=6, frameon=False, loc="lower right")
    for a in axs[1]: a.set_xlabel("Optimization iteration")
    for a in axs[:, 0]: a.set_ylabel(r"FBC $\bar H^{(n)}$")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_F, "A3_fbc_seed0.png")); plt.close(fig)
    # A4: stopping statistic
    fig, axs = plt.subplots(2, 3, figsize=(W2, 3.4), sharex=True)
    for a, c in zip(axs.ravel(), CONFIGS):
        lg = runs[f"{c}_s0"]["log"]
        rr_ = np.where(np.isfinite(lg["ratio"]) & (lg["ratio"] > 0), lg["ratio"], np.nan)
        a.semilogy(lg["step"], rr_, color=COL[c], lw=0.7)
        st = runs[f"{c}_s0"]["s"]["stop_paper_eq8"]["t"]
        if st:
            a.axvline(st, color="#1fbf4a", lw=1.0)
        a.set_title(c + ("" if st else " (Eq. 8 did not fire)")); a.grid(alpha=0.3, lw=0.4)
    for a in axs[1]: a.set_xlabel("Optimization iteration")
    for a in axs[:, 0]: a.set_ylabel(r"$r = \mathcal{B}/\mathcal{S}$")
    fig.tight_layout(); fig.savefig(os.path.join(OUT_F, "A4_ratio_seed0.png")); plt.close(fig)
    # A5: reconstructions seed 0 (best and final), same grey scale
    fig, axs = plt.subplots(2, 7, figsize=(W2, 2.55))
    axs[0, 0].imshow(ref, cmap="gray", vmin=0, vmax=1); axs[0, 0].set_title("(a) reference", fontsize=6.5)
    axs[1, 0].imshow(noisy, cmap="gray", vmin=0, vmax=1); axs[1, 0].set_title(f"(b) noisy {b['noisy_psnr']:.2f} dB", fontsize=6.5)
    for j, c in enumerate(CONFIGS, 1):
        r = runs[f"{c}_s0"]
        ob = np.load(os.path.join(r["dir"], "oracle_best.npy"))[0]
        axs[0, j].imshow(ob, cmap="gray", vmin=0, vmax=1); axs[0, j].set_title(f"{c} best @{r['s']['oracle_step']}\n{r['s']['oracle_psnr']:.2f} dB", fontsize=6)
        axs[1, j].imshow(r["final"], cmap="gray", vmin=0, vmax=1); axs[1, j].set_title(f"{c} step 4,999\n{r['s']['final_psnr']:.2f} dB", fontsize=6)
    for a in axs.ravel(): a.axis("off")
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT_F, "A5_reconstructions_seed0.png")); plt.close(fig)
    # A6: zoom (rows 0-191, traces 0-191 = upper-left 768 ms x 192 traces): reference, noisy, A2 best, B14 final, Dpaper final
    sl = (slice(0, 192), slice(0, 192))
    panels = [("reference", ref), ("noisy input", noisy), ("A2 best (oracle)", np.load(os.path.join(runs["A2_s0"]["dir"], "oracle_best.npy"))[0]),
              ("B14 step 4,999", runs["B14_s0"]["final"]), ("Dpaper step 4,999", runs["Dpaper_s0"]["final"]), ("A1 step 4,999", runs["A1_s0"]["final"])]
    fig, axs = plt.subplots(1, 6, figsize=(W2, 1.45))
    for a, (t_, im) in zip(axs, panels):
        a.imshow(im[sl], cmap="gray", vmin=0, vmax=1); a.set_title(t_, fontsize=6.5); a.axis("off")
    fig.tight_layout(pad=0.2); fig.savefig(os.path.join(OUT_F, "A6_zoom_seed0.png")); plt.close(fig)
    return res


# ----------------------------------------------------------------------------------------------- Track B
def local_corr(a, b, w=31):
    ma, mb = uniform_filter(a, w), uniform_filter(b, w)
    cab = uniform_filter(a * b, w) - ma * mb
    va = uniform_filter(a * a, w) - ma ** 2
    vb = uniform_filter(b * b, w) - mb ** 2
    return cab / np.sqrt(np.maximum(va * vb, 1e-20))


def acf1(e, axis):
    e = e - e.mean()
    a = np.take(e, range(1, e.shape[axis]), axis=axis)
    b = np.take(e, range(0, e.shape[axis] - 1), axis=axis)
    return float(np.sum(a * b) / np.sum(e * e))


def coherence(img, win=64, step=32):
    a = img - 0.5 if img.min() >= 0 else img
    vals = []
    for t0 in range(0, a.shape[0] - win + 1, step):
        seg = a[t0:t0 + win]
        seg = seg - seg.mean(0, keepdims=True)
        n = np.linalg.norm(seg, axis=0)
        c = np.sum(seg[:, 1:] * seg[:, :-1], 0) / np.maximum(n[1:] * n[:-1], 1e-20)
        vals.append(c)
    return float(np.mean(np.concatenate(vals)))


def spectrum(img):
    a = img - img.mean(0, keepdims=True)
    return np.abs(np.fft.rfft(a, axis=0)).mean(1)


def track_b():
    runs = load("trackB")
    x = ref
    ax_ = x - 0.5
    f = np.fft.rfftfreq(512, DT)
    Ax = spectrum(ax_)
    band = Ax >= 0.5 * Ax.max()
    fl, fh = float(f[band].min()), float(f[band].max())
    above = f > fh
    res = dict(id=RID, track="B (original field data; no clean reference; no PSNR/SSIM quality claim)", steps=5000, seeds=[0, 1],
               definitions=__doc__.split("Track B measures")[1].split("Usage")[0].strip(),
               input=dict(coherence=coherence(x), signal_band_hz=[fl, fh], nyquist_hz=float(f[-1])), runs={}, by_config={})
    for k, r in runs.items():
        s, lg, o = r["s"], r["log"], r["final"]
        ao, e = o - 0.5, x - o
        lc = local_corr(ao, e)
        Ao = spectrum(ao)
        st = s["stop_paper_eq8"]
        res["runs"][k] = dict(cfg=r["cfg"], seed=r["seed"], run=os.path.basename(r["dir"]),
                              snr_est_db=float(10 * np.log10(np.sum(ao ** 2) / np.sum(e ** 2))),
                              residual_rms_rel=float(np.sqrt(np.mean(e ** 2)) / np.sqrt(np.mean(ax_ ** 2))),
                              rho_output_residual=float(np.corrcoef(ao.ravel(), e.ravel())[0, 1]),
                              local_rho_mean_abs=float(np.mean(np.abs(lc))), local_rho_frac_gt_0_3=float(np.mean(np.abs(lc) > 0.3)),
                              resid_acf1_time=acf1(e, 0), resid_acf1_trace=acf1(e, 1), resid_excess_kurtosis=float(kurtosis(e.ravel())),
                              coherence_output=coherence(o), coherence_residual=coherence(e),
                              transfer_in_band=float(np.mean(Ao[band] / Ax[band])), transfer_above_band=float(np.mean(Ao[above] / Ax[above])),
                              fbc_final=[float(lg[f"fbc{bb}"][-1]) for bb in range(1, 6)],
                              fit_psnr_vs_input_final=s["final_psnr"], stop_t=st["t"], fit_psnr_vs_input_at_stop=st["psnr"],
                              stop_code_step=(s["stop_code_eq8"] or {}).get("step"), n_fallbacks=s["n_fallbacks"], n_nan=s["n_nan"])
    keys = ["snr_est_db", "residual_rms_rel", "rho_output_residual", "local_rho_mean_abs", "local_rho_frac_gt_0_3", "resid_acf1_time",
            "resid_acf1_trace", "resid_excess_kurtosis", "coherence_output", "coherence_residual", "transfer_in_band", "transfer_above_band",
            "fit_psnr_vs_input_final"]
    for c in CONFIGS:
        rr = [v for v in res["runs"].values() if v["cfg"] == c]
        res["by_config"][c] = {kk: ms([v[kk] for v in rr]) for kk in keys}
        res["by_config"][c].update(stop_fired=sum(v["stop_t"] is not None for v in rr), stop_t=[v["stop_t"] for v in rr],
                                   fbc_final=[float(np.mean([v["fbc_final"][bb] for v in rr])) for bb in range(5)])
    res["note"] = ("fit_psnr_vs_input_* is PSNR of the output against the field data it was fitted to: a fitting measure, NOT a quality "
                   "measure (higher = closer copy of the input, noise included). Metrics use the last step (4,999); outputs at the "
                   "Eq. (8) stop were not saved as arrays, so stop-step panels use the nearest saved snapshot (8-bit PNG) for display only.")
    json.dump(res, open(os.path.join(OUT_M, f"full_{RID}_trackB.json"), "w"), indent=1)

    # B1: input / output / residual (seed 0, step 4,999), same scale; residual x2 display gain
    fig, axs = plt.subplots(3, 6, figsize=(W2, 3.75))
    for j, c in enumerate(CONFIGS):
        o = runs[f"{c}_s0"]["final"]
        axs[0, j].imshow(x, cmap="gray", vmin=0, vmax=1); axs[0, j].set_title(c, fontsize=7)
        axs[1, j].imshow(o, cmap="gray", vmin=0, vmax=1)
        axs[2, j].imshow(0.5 + 2 * (x - o), cmap="gray", vmin=0, vmax=1)
    axs[0, 0].set_ylabel("input (field)", fontsize=7); axs[1, 0].set_ylabel("output, step 4,999", fontsize=7)
    axs[2, 0].set_ylabel(r"residual $\times 2$", fontsize=7)
    for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT_F, "B1_panels_seed0.png")); plt.close(fig)
    # B2: local correlation maps
    fig, axs = plt.subplots(1, 6, figsize=(W2, 1.55))
    for a, c in zip(axs, CONFIGS):
        o = runs[f"{c}_s0"]["final"]
        im = a.imshow(local_corr(o - 0.5, x - o), cmap="RdBu_r", vmin=-1, vmax=1)
        a.set_title(f"{c}  mean$|\\rho|$={res['runs'][f'{c}_s0']['local_rho_mean_abs']:.2f}", fontsize=6); a.axis("off")
    fig.colorbar(im, ax=axs, fraction=0.012, pad=0.01)
    fig.savefig(os.path.join(OUT_F, "B2_local_corr_seed0.png"), bbox_inches="tight"); plt.close(fig)
    # B3: amplitude spectra (output and residual), seed 0
    fig, axs = plt.subplots(1, 2, figsize=(W2, 2.3), sharey=True)
    for a, what in zip(axs, ["output", "residual"]):
        a.semilogy(f, Ax, color="k", lw=1.1, label="input (field)")
        for c in CONFIGS:
            o = runs[f"{c}_s0"]["final"]
            a.semilogy(f, spectrum(o - 0.5 if what == "output" else x - o), color=COL[c], lw=0.8, label=c)
        a.axvspan(fl, fh, color="0.85", lw=0); a.set_xlim(0, f[-1]); a.set_xlabel("Frequency (Hz)")
        a.set_title(f"{what} spectrum"); a.grid(alpha=0.3, lw=0.4)
    axs[0].set_ylabel("Mean amplitude"); axs[1].legend(fontsize=6, frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(os.path.join(OUT_F, "B3_spectra_seed0.png")); plt.close(fig)
    # B4: f-k spectra for input, Dpaper output/residual, A1 output/residual
    def fk(a_):
        return 20 * np.log10(np.abs(np.fft.fftshift(np.fft.fft2(a_ - a_.mean())))[256:, :] + 1e-6)
    pan = [("input", ax_), ("Dpaper output", runs["Dpaper_s0"]["final"] - 0.5), ("Dpaper residual", x - runs["Dpaper_s0"]["final"]),
           ("A1 output", runs["A1_s0"]["final"] - 0.5), ("A1 residual", x - runs["A1_s0"]["final"])]
    vmax = fk(ax_).max()
    fig, axs = plt.subplots(1, 5, figsize=(W2, 1.75), sharey=True)
    for a, (t_, im) in zip(axs, pan):
        h = a.imshow(fk(im), cmap="magma", vmin=vmax - 60, vmax=vmax, aspect="auto", origin="lower",
                     extent=[-0.5, 0.5, 0, 1 / (2 * DT)])
        a.set_title(t_, fontsize=7); a.set_xlabel("k (cycles/trace)", fontsize=6.5)
    axs[0].set_ylabel("f (Hz)"); fig.colorbar(h, ax=axs, fraction=0.012, pad=0.01, label="dB")
    fig.savefig(os.path.join(OUT_F, "B4_fk_seed0.png"), bbox_inches="tight"); plt.close(fig)
    # B5: FBC (reference = field data) and stopping ratio, seed 0
    fig, axs = plt.subplots(2, 6, figsize=(W2, 2.9), sharex=True)
    for j, c in enumerate(CONFIGS):
        lg = runs[f"{c}_s0"]["log"]; st = runs[f"{c}_s0"]["s"]["stop_paper_eq8"]["t"]
        for bb in range(5):
            axs[0, j].plot(lg["step"], lg[f"fbc{bb + 1}"], color=plt.cm.copper(0.15 + bb * 0.18), lw=0.7)
        rr_ = np.where(np.isfinite(lg["ratio"]) & (lg["ratio"] > 0), lg["ratio"], np.nan)
        axs[1, j].semilogy(lg["step"], rr_, color=COL[c], lw=0.6)
        for a in axs[:, j]:
            if st: a.axvline(st, color="#1fbf4a", lw=0.9)
            a.grid(alpha=0.3, lw=0.4)
        axs[0, j].set_title(c + ("" if st else "\n(no stop)"), fontsize=7); axs[0, j].set_ylim(0, 1.02)
        axs[1, j].set_xlabel("iteration", fontsize=6.5)
    axs[0, 0].set_ylabel("FBC"); axs[1, 0].set_ylabel("r = B/S")
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT_F, "B5_fbc_ratio_seed0.png")); plt.close(fig)
    # B6: nearest saved snapshot at or before the Eq. (8) stop vs step 4,999 (display only)
    from matplotlib.image import imread
    fig, axs = plt.subplots(2, 6, figsize=(W2, 2.65))
    for j, c in enumerate(CONFIGS):
        r = runs[f"{c}_s0"]; st = r["s"]["stop_paper_eq8"]["t"]
        snaps = sorted(glob.glob(os.path.join(r["dir"], "snapshots", "iter_*.png")))
        steps = [int(os.path.basename(p)[5:10]) for p in snaps]
        if st:
            cand = [(s_, p) for s_, p in zip(steps, snaps) if s_ <= st]
            s_, p = cand[-1]
            im = imread(p); im = im[..., 0] if im.ndim == 3 else im
            axs[0, j].imshow(im, cmap="gray", vmin=0, vmax=1); axs[0, j].set_title(f"{c}: stop {st}\n(snapshot {s_})", fontsize=6)
        else:
            axs[0, j].text(0.5, 0.5, "Eq. (8)\ndid not fire", ha="center", va="center", fontsize=7, transform=axs[0, j].transAxes)
            axs[0, j].set_title(f"{c}: no stop", fontsize=6); axs[0, j].set_frame_on(False)
        axs[1, j].imshow(r["final"], cmap="gray", vmin=0, vmax=1); axs[1, j].set_title("step 4,999", fontsize=6)
    for a in axs.ravel(): a.set_xticks([]); a.set_yticks([])
    fig.tight_layout(pad=0.3); fig.savefig(os.path.join(OUT_F, "B6_stop_vs_final_seed0.png")); plt.close(fig)
    return res


if __name__ == "__main__":
    a = track_a()
    b = track_b()
    print("Track A:", {c: (round(v["final_psnr"][0], 2), v["stop_fired"]) for c, v in a["by_config"].items()})
    print("Track B:", {c: (round(v["snr_est_db"][0], 2), v["stop_fired"]) for c, v in b["by_config"].items()})
    print("figures:", sorted(os.listdir(OUT_F)))
