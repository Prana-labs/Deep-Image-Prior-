"""Figures + pipeline-compatibility measurements for the prepared Marmousi2 crop.

Uses the UNCHANGED metric code copied from improved_DIP (seismic_DIP/baseline_code_snapshot/dip/metrics.py)
and compares the seismic crop with the F16 natural image the pipeline was validated on.
No metric is modified. Nothing here trains a network.

Usage: python inspect_compatibility.py <research_root> <baseline_code_snapshot_dir> <f16_png>
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

root, snap, f16_png = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, snap)
from dip.metrics import FBC, blur_sharp_ratio, psnr, ssim, rgb2gray  # unchanged copies

P = os.path.join(root, "dataset/processed")
F = os.path.join(root, "plots/phase1_data")
os.makedirs(F, exist_ok=True)
rec = json.load(open(os.path.join(P, "preprocessing_record.json")))
full = np.load(os.path.join(P, "full_section_traces_x_samples_float64.npy"))
A = np.load(os.path.join(P, "crop_raw_float64.npy"))
clean = np.load(os.path.join(P, "clean_chw3_512_float32.npy"))
nA = np.load(os.path.join(P, "noisy_A_gray_repeated_s0_sigma25_chw3.npy"))
nB = np.load(os.path.join(P, "noisy_B_original_per_channel_s0_sigma25_chw3.npy"))
p = rec["normalisation"]["p"]
hwc = lambda chw: np.ascontiguousarray(chw.transpose(1, 2, 0))
out = {}

# F16 reference (natural image), same noise model as the original script
import imageio.v2 as imageio
f16 = imageio.imread(f16_png).astype(np.float32)[..., :3] / 255.0
f16_chw = f16.transpose(2, 0, 1).copy()
np.random.seed(0)
f16_noisy = np.clip(f16_chw + np.random.normal(scale=25 / 255, size=f16_chw.shape), 0, 1).astype(np.float32)

# ---------- 1. spectral energy per FBC ring (does each band contain signal?) ----------
def ring_energy(gray):
    fb = FBC(np.repeat(gray[..., None], 3, 2), 0.2)
    ps = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    tot = ps.sum()
    used = sum(ps.ravel()[i].sum() for i in fb.band_idx)
    return [float(ps.ravel()[i].sum() / tot) for i in fb.band_idx], float(1 - used / tot), fb.band_cnt

seis_gray = clean[0].astype(np.float64)
f16_gray = rgb2gray(f16).astype(np.float64)
e_s, corner_s, cnt = ring_energy(seis_gray)
e_f, corner_f, _ = ring_energy(f16_gray)
noise_share = 1 / 5  # white noise: energy share proportional to bin count
out["fbc_ring_energy_fraction"] = {
    "band_bin_counts": cnt,
    "white_noise_share_by_bins": [c / (512 * 512) for c in cnt],
    "seismic_clean": e_s, "seismic_corners_outside_rings": corner_s,
    "f16_clean": e_f, "f16_corners_outside_rings": corner_f}

# per-ring clean-signal-to-noise power ratio for the provisional sigma
sig = 25 / 255
def ring_snr(gray):
    fb = FBC(np.repeat(gray[..., None], 3, 2), 0.2)
    ps = np.abs(np.fft.fftshift(np.fft.fft2(gray - gray.mean()))) ** 2
    npow = sig ** 2 * gray.size  # expected |FFT(noise)|^2 per bin
    return [float(10 * np.log10(ps.ravel()[i].mean() / npow)) for i in fb.band_idx]
out["per_ring_signal_to_noise_db_sigma25"] = {"seismic": ring_snr(seis_gray), "f16": ring_snr(f16_gray)}

# FBC an ideal denoiser would score (output = clean), reference = noisy target as in the code
def fbc_of(out_hwc, ref_hwc):
    return FBC(ref_hwc, 0.2)(out_hwc)
out["fbc_if_output_equals_clean"] = {"seismic_noisyA": fbc_of(hwc(clean), hwc(nA)),
                                     "seismic_noisyB": fbc_of(hwc(clean), hwc(nB)),
                                     "f16": fbc_of(f16, hwc(f16_noisy))}

# ---------- 2. blur / sharpness / ratio (stopping statistic) ----------
def bsr(chw):
    b, s, r = blur_sharp_ratio(hwc(chw))
    return {"B": float(b), "S": float(s), "r": float(r)}
blur2 = lambda chw: np.stack([gaussian_filter(c, 2) for c in chw]).astype(np.float32)
out["blur_sharpness"] = {
    "seismic_clean": bsr(clean), "seismic_noisyA": bsr(nA), "seismic_noisyB": bsr(nB),
    "seismic_clean_gauss_blur2": bsr(blur2(clean)),
    "seismic_constant_gray_0.5": bsr(np.full_like(clean, 0.5)),
    "f16_clean": bsr(f16_chw), "f16_noisy": bsr(f16_noisy), "f16_gauss_blur2": bsr(blur2(f16_chw))}

out["psnr_ssim_inputs"] = {
    "seismic_noisyA": [psnr(clean, nA), ssim(clean, nA)], "seismic_noisyB": [psnr(clean, nB), ssim(clean, nB)],
    "seismic_blur2": [psnr(clean, blur2(clean)), ssim(clean, blur2(clean))],
    "seismic_constant_0.5": [psnr(clean, np.full_like(clean, 0.5)), ssim(clean, np.full_like(clean, 0.5))],
    "f16_noisy": [psnr(f16_chw, f16_noisy), ssim(f16_chw, f16_noisy)]}

# ---------- 3. noise-free check of the reference ----------
first_nz = np.argmax(full != 0, axis=1)
kz = np.fft.rfftfreq(full.shape[1], d=5.0)          # cycles / m
spec = np.mean(np.abs(np.fft.rfft(full, axis=1)) ** 2, axis=0)
spec_db = 10 * np.log10(spec / spec.max() + 1e-30)
out["reference_noise_free_checks"] = {
    "traces_with_exact_zero_top_sample": int((full[:, 0] == 0).sum()),
    "n_traces": int(full.shape[0]),
    "exact_zero_samples_total": int((full == 0).sum()),
    "vertical_spectrum_db_at_nyquist": float(spec_db[-1]),
    "vertical_spectrum_floor_db_top_quarter_band": float(np.median(spec_db[int(0.75 * len(spec_db)):])),
    "peak_vertical_wavenumber_cyc_per_km": float(kz[np.argmax(spec)] * 1000)}

json.dump(out, open(os.path.join(root, "metrics/phase1_compatibility.json"), "w"), indent=1)

# ---------- figures ----------
vm = p
fig, ax = plt.subplots(figsize=(13, 4.2))
ext = [0, 17.0, 3.5, 0]
ax.imshow(full.T, cmap="gray", vmin=-vm, vmax=vm, aspect="auto", extent=ext)
x0, x1 = 6.9, 10.09375 + 0.00625
ax.add_patch(plt.Rectangle((x0, 0.5), x1 - x0, 2.56, fill=False, ec="#e4572e", lw=2))
ax.set_xlabel("x (km)  [CDP 1–2721, 6.25 m]"); ax.set_ylabel("depth (km)")
ax.set_title("Marmousi2 SYNTHETIC.segy (depth). Red box: approved crop, CDP 1105–1616 × samples 100–611")
fig.tight_layout(); fig.savefig(os.path.join(F, "01_full_section_with_crop.png"), dpi=130); plt.close(fig)

ext_c = [6.9, 10.1, 3.055, 0.5]
fig, axs = plt.subplots(1, 3, figsize=(15, 5.2))
for a_, img, t in zip(axs, [clean[0], nA[0], nA[0] - clean[0]],
                      ["clean x (normalised, 0.5 = zero amplitude)", "noisy y, variant A (σ = 25/255, seed 0)",
                       "y − x (realised noise incl. clipping)"]):
    lim = (0, 1) if not t.startswith("y") else (-0.3, 0.3)
    im = a_.imshow(img, cmap="gray", vmin=lim[0], vmax=lim[1], extent=ext_c, aspect="auto")
    a_.set_title(t, fontsize=11); a_.set_xlabel("x (km)")
axs[0].set_ylabel("depth (km)")
fig.tight_layout(); fig.savefig(os.path.join(F, "02_clean_noisy_noise.png"), dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(A.ravel(), bins=400, color="#3b6ea5")
for v in (-p, p):
    ax.axvline(v, color="#e4572e", ls="--", lw=1)
ax.set_yscale("log"); ax.set_xlabel("raw amplitude A (crop)"); ax.set_ylabel("count (log)")
ax.set_title(f"Crop amplitudes; dashed: ±p = ±{p:.4f} (99.9th pct of |A|), {rec['normalisation']['n_clipped_total']} values clipped")
fig.tight_layout(); fig.savefig(os.path.join(F, "03_amplitude_histogram.png"), dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(12, 5.4))
for a_, g, t in zip(axs, [seis_gray, f16_gray], ["Marmousi2 crop", "F16 (natural image)"]):
    ps = np.log10(np.abs(np.fft.fftshift(np.fft.fft2(g - g.mean()))) + 1e-6)
    a_.imshow(ps, cmap="magma", vmin=np.percentile(ps, 5), vmax=ps.max())
    for r in FBC(np.repeat(g[..., None], 3, 2), 0.2).radii:
        a_.add_patch(plt.Circle((256, 256), r, fill=False, ec="w", lw=0.8))
    a_.set_title(f"log |F| of clean {t} with the 5 FBC rings"); a_.axis("off")
fig.tight_layout(); fig.savefig(os.path.join(F, "04_spectrum_fbc_rings.png"), dpi=130); plt.close(fig)

fig, axs = plt.subplots(1, 2, figsize=(12, 4))
b = np.arange(1, 6); w = 0.38
axs[0].bar(b - w / 2, e_s, w, label="Marmousi2 clean", color="#3b6ea5")
axs[0].bar(b + w / 2, e_f, w, label="F16 clean", color="#e4a72e")
axs[0].plot(b, [c / 512 ** 2 for c in cnt], "k_", ms=22, mew=2, label="white noise share")
axs[0].set_yscale("log"); axs[0].set_xlabel("FBC band"); axs[0].set_ylabel("fraction of spectral energy")
axs[0].legend(fontsize=9); axs[0].set_title("Where the signal energy sits")
axs[1].plot(b, out["per_ring_signal_to_noise_db_sigma25"]["seismic"], "o-", label="Marmousi2", color="#3b6ea5")
axs[1].plot(b, out["per_ring_signal_to_noise_db_sigma25"]["f16"], "s-", label="F16", color="#e4a72e")
axs[1].axhline(0, color="k", lw=0.8); axs[1].set_xlabel("FBC band"); axs[1].set_ylabel("signal / noise power (dB)")
axs[1].legend(); axs[1].set_title("Per-band SNR at σ = 25/255")
fig.tight_layout(); fig.savefig(os.path.join(F, "05_fbc_band_energy_snr.png"), dpi=130); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.6))
ax.plot(kz * 1000, spec_db, color="#3b6ea5")
ax.set_xlabel("vertical wavenumber (cycles/km)"); ax.set_ylabel("power (dB re max)")
ax.set_title("Mean vertical spectrum of the full SYNTHETIC section (noise-free check)")
fig.tight_layout(); fig.savefig(os.path.join(F, "06_vertical_spectrum.png"), dpi=130); plt.close(fig)

print(json.dumps(out, indent=1))
