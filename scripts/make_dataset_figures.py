"""Line-32 dataset figures used in the paper (Figs. 4 and 5): candidate crops on the full line and the C1 inputs.
These two figures were first produced by short inline commands during the study; this script reproduces them.
Reads Line32_Research/dataset/raw/CSDS32_1.SGY (read-only) and dataset/processed/C1/. The whole-line quicklook
(Fig. 3) comes from Line32_Research/scripts/inspect_segy.py; the Marmousi2 figures (Figs. 1, 2) from
Marmousi2_Research/scripts/inspect_compatibility.py.
Usage (from the repository root): python scripts/make_dataset_figures.py
"""
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

L = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "Line32_Research")
OUT = os.path.join(L, "inspection")
os.makedirs(OUT, exist_ok=True)

# Fig. 4: candidate crops (IBM float decoded directly; 5,688 traces x 3,000 samples, 240-byte trace headers)
p, ns = os.path.join(L, "dataset", "raw", "CSDS32_1.SGY"), 3000
tr = np.memmap(p, dtype=np.dtype([("h", "u1", 240), ("d", ">u4", ns)]), mode="r", offset=3600, shape=(5688,))
u = np.asarray(tr["d"]).astype(np.uint32)
d = np.where(u >> 31, -1.0, 1.0) * ((u & 0xFFFFFF) / float(1 << 24)) * np.power(16.0, ((u >> 24) & 0x7F).astype(np.int64) - 64)
bad = np.where((np.abs(d) > 1e6).any(1))[0]
C = [("C1 (proposed)", 1760, 208, "tab:red"), ("C2 (alternative)", 2480, 272, "tab:blue")]
fig = plt.figure(figsize=(16, 10)); g = fig.add_gridspec(2, 2, height_ratios=[1, 1.1])
ax = fig.add_subplot(g[0, :]); clip = 1840
ax.imshow(np.clip(d, -1e4, 1e4).T, cmap="gray", vmin=-clip, vmax=clip, aspect="auto", extent=[0, 5688, 12, 0])
for b in bad:
    ax.axvline(b, color="orange", lw=0.6, alpha=0.8)
for n, t0, s0, c in C:
    ax.add_patch(Rectangle((t0, s0 * 0.004), 512, 512 * 0.004, fill=False, ec=c, lw=2)); ax.text(t0, s0 * 0.004 - 0.15, n, color=c, fontsize=10)
ax.set_xlabel("trace index (0-based)"); ax.set_ylabel("time (s)")
ax.set_title(f"Line 32 (U032) stack; orange = {len(bad)} traces with corrupt samples; boxes = candidate 512 x 512 crops")
for k, (n, t0, s0, c) in enumerate(C):
    w = d[t0:t0 + 512, s0:s0 + 512]; pp = np.percentile(np.abs(w), 99.9)
    a = fig.add_subplot(g[1, k])
    a.imshow(w.T, cmap="gray", vmin=-pp, vmax=pp, extent=[t0, t0 + 512, (s0 + 512) * 0.004, s0 * 0.004], aspect="auto")
    a.set_title(f"{n}: traces {t0}-{t0 + 511}, samples {s0}-{s0 + 511} ({s0 * 0.004:.2f}-{(s0 + 511) * 0.004:.2f} s), clip ±p99.9", fontsize=9, color=c)
    a.set_xlabel("trace"); a.set_ylabel("time (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "crop_candidates.png"), dpi=95); plt.close(fig)

# Fig. 5: C1 inputs (Track A reference = Track B input, Track A noisy input, histogram)
P = os.path.join(L, "dataset", "processed", "C1")
r = json.load(open(os.path.join(P, "preprocessing_record.json")))
ref = np.load(os.path.join(P, "reference_gray_512_float32.npy"))
noi = np.load(os.path.join(P, "trackA_noisy_gray_repeated_s0_sigma25_chw3.npy"))[0]
t0, t1 = r["crop"]["time_s"]; c0, c1 = r["crop"]["cdp_inclusive"]; ext = [c0, c1, t1, t0]
fig, ax = plt.subplots(1, 3, figsize=(17, 5.6))
ax[0].imshow(ref, cmap="gray", vmin=0, vmax=1, extent=ext, aspect="auto")
ax[0].set_title("Track A reference = Track B input (field crop C1, normalised)", fontsize=9)
ax[1].imshow(noi, cmap="gray", vmin=0, vmax=1, extent=ext, aspect="auto")
ax[1].set_title(f"Track A input: + Gaussian σ=25/255, seed 0 (PSNR {r['trackA_noise']['psnr_db_vs_reference']:.2f} dB)", fontsize=9)
ax[2].hist(ref.ravel(), bins=200, color="k"); ax[2].set_title("normalised amplitude histogram (0.5 = zero amplitude)", fontsize=9)
for a in ax[:2]:
    a.set_xlabel("CDP"); a.set_ylabel("time (s)")
fig.tight_layout(); fig.savefig(os.path.join(OUT, "C1_inputs.png"), dpi=90); plt.close(fig)
print("wrote", os.path.join(OUT, "crop_candidates.png"), "and C1_inputs.png")
