"""USGS line 32 stack (CSDS32_1.SGY) -> approved 512x512 DIP inputs for Part B, crop C1.

Approved (user, 2026-11-29): crop C1 = zero-based trace indices 1760-2271, zero-based samples 208-719;
3 repeated channels; p = 99.9th percentile of |A| over the crop; A_norm = (clip(A,-p,p)+p)/(2p);
Track A noise: one N(0, 25/255) realisation, numpy RandomState(0), repeated on 3 channels, clipped to [0,1]
(identical procedure to Marmousi2 noise variant A). Track B: the normalised crop itself, no added noise.

DATA-HANDLING POLICY (approved requirement: nothing is silently interpolated, replaced or filtered):
  * corrupt samples (non-finite or |A| > 1e6, i.e. the IBM overflow values +-1.7e38 found in 36 traces),
  * zeroed samples (water column above the seabed is exactly 0),
  * traces ending early (trailing run of exact zeros reaching into the window),
  * dead traces (all zero)
  -> none of these may occur inside the crop. The script CHECKS every sample of the window and REFUSES to write any
     output if one is found (exit code 3). It never repairs data. The only amplitude operation is the approved p99.9
     clip of the normalisation (counted and reported), as for Marmousi2.
Reads the raw file read-only and verifies its SHA-256 first.
Usage: python prepare_line32.py <Line32_Research root> [--crop C1]
"""
import argparse
import codecs
import datetime
import hashlib
import json
import os
import sys

import numpy as np

RAW = "dataset/raw/CSDS32_1.SGY"
RAW_SHA = "784dcbe1d00cfb02b9197912e6365c7c21e5a2af1d8d12e0d1b4cf57d611ac53"
CROPS = {"C1": (1760, 2271, 208, 719), "C2": (2480, 2991, 272, 783)}
NTR, NS, DT_US = 5688, 3000, 4000
PCT, SEED, SIGMA255 = 99.9, 0, 25.0
CORRUPT_ABS = 1e6


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ibm2f(u):
    u = u.astype(np.uint32)
    return (np.where(u >> 31, -1.0, 1.0) * ((u & 0xFFFFFF) / float(1 << 24))
            * np.power(16.0, ((u >> 24) & 0x7F).astype(np.int64) - 64))


def stats(a):
    a = np.asarray(a, np.float64)
    return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()),
                abs_p99_9=float(np.percentile(np.abs(a), PCT)), n=int(a.size), n_exact_zero=int((a == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--crop", default="C1", choices=sorted(CROPS))
    a = ap.parse_args()
    raw_p = os.path.join(a.root, RAW)
    h = sha256(raw_p)
    if h != RAW_SHA:
        sys.exit(f"raw SHA-256 mismatch: {h}")
    t0, t1, s0, s1 = CROPS[a.crop]
    out = os.path.join(a.root, "dataset", "processed", a.crop)
    if os.path.exists(os.path.join(out, "preprocessing_record.json")):
        sys.exit(f"{out} already prepared; refusing to overwrite (move it aside first)")

    text = codecs.decode(open(raw_p, "rb").read(3200), "cp500")
    rec_dt = np.dtype([("h", "u1", 240), ("d", ">u4", NS)])
    assert os.path.getsize(raw_p) == 3600 + NTR * rec_dt.itemsize
    tr = np.memmap(raw_p, dtype=rec_dt, mode="r", offset=3600, shape=(NTR,))
    hdr = np.asarray(tr["h"])
    be = lambda o, d: np.frombuffer(np.ascontiguousarray(hdr[:, o:o + np.dtype(d).itemsize]).tobytes(), d).astype(np.int64)
    cdp, ns_h, dt_h = be(20, ">i4"), be(114, ">u2"), be(116, ">u2")
    data = ibm2f(np.asarray(tr["d"]))                      # traces x samples, float64, exact IBM decode

    # whole-line facts (for the record; nothing is changed)
    corrupt = ~np.isfinite(data) | (np.abs(data) > CORRUPT_ABS)
    zero = data == 0
    last_nz = NS - 1 - np.argmax(~zero[:, ::-1], axis=1)
    first_nz = np.argmax(~zero, axis=1)
    line = {"n_corrupt_samples": int(corrupt.sum()), "traces_with_corrupt": np.flatnonzero(corrupt.any(1)).tolist(),
            "frac_exact_zero": float(zero.mean()), "n_dead_traces": int(zero.all(1).sum()),
            "first_nonzero_sample_range": [int(first_nz.min()), int(first_nz.max())],
            "n_traces_ending_before_last_sample": int((last_nz < NS - 1).sum())}

    # window checks: refuse on any violation
    W = data[t0:t1 + 1, s0:s1 + 1]
    chk = {"shape_traces_x_samples": list(W.shape),
           "n_corrupt_in_window": int(corrupt[t0:t1 + 1, s0:s1 + 1].sum()),
           "n_exact_zero_in_window": int(zero[t0:t1 + 1, s0:s1 + 1].sum()),
           "n_traces_ending_inside_or_above_window": int((last_nz[t0:t1 + 1] < s1).sum()),
           "n_traces_starting_inside_window": int((first_nz[t0:t1 + 1] > s0).sum()),
           "n_dead_traces_in_window": int(zero[t0:t1 + 1].all(1).sum()),
           "header_ns_dt_constant": bool(np.all(ns_h == NS) and np.all(dt_h == DT_US)),
           "cdp_consecutive_in_window": bool(np.all(np.diff(cdp[t0:t1 + 1]) == 1)),
           "max_abs_over_p99_9": float(np.abs(W).max() / np.percentile(np.abs(W), PCT))}
    ok = (chk["shape_traces_x_samples"] == [512, 512] and chk["n_corrupt_in_window"] == 0 and chk["n_exact_zero_in_window"] == 0
          and chk["n_traces_ending_inside_or_above_window"] == 0 and chk["n_traces_starting_inside_window"] == 0
          and chk["n_dead_traces_in_window"] == 0 and chk["header_ns_dt_constant"] and chk["cdp_consecutive_in_window"])
    if not ok:
        print(json.dumps(chk, indent=1))
        sys.exit(3)

    os.makedirs(out)
    A = W.T.copy()                                         # rows = time samples, columns = traces
    np.save(os.path.join(out, "crop_raw_float64.npy"), A)
    p = float(np.percentile(np.abs(A), PCT))
    hi, lo = int((A > p).sum()), int((A < -p).sum())
    An = (np.clip(A, -p, p) + p) / (2 * p)
    ref_gray = An.astype(np.float32)
    ref = np.repeat(ref_gray[None], 3, axis=0)
    np.save(os.path.join(out, "reference_gray_512_float32.npy"), ref_gray)
    np.save(os.path.join(out, "reference_chw3_512_float32.npy"), ref)

    sig = SIGMA255 / 255.0
    rs = np.random.RandomState(SEED)
    n = rs.normal(scale=sig, size=(512, 512))
    noisy = np.repeat(np.clip(ref_gray + n, 0, 1).astype(np.float32)[None], 3, axis=0)
    fn_noisy = f"trackA_noisy_gray_repeated_s{SEED}_sigma{int(SIGMA255)}_chw3.npy"
    np.save(os.path.join(out, fn_noisy), noisy)
    d = noisy.astype(np.float64) - ref
    mse = float(np.mean(d ** 2))

    rec = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "loader": "line32", "dataset": "USGS US East Coast line 32 stack (CSDS32_1.SGY)", "crop_id": a.crop,
           "source_file": os.path.relpath(raw_p, a.root), "source_sha256": h, "numpy": np.__version__,
           "python": sys.version.split()[0],
           "textual_header_C13_C17_C19": [text[12 * 80:13 * 80].strip(), text[16 * 80:17 * 80].strip(), text[18 * 80:19 * 80].strip()],
           "whole_line_facts": line,
           "data_handling_policy": ("No interpolation, replacement, despiking, muting or filtering. Corrupt samples, zeroed samples, "
                                    "traces ending early and dead traces are excluded by crop choice; the window is checked sample by "
                                    "sample and the script refuses to write output on any violation. Only operation on amplitudes: the "
                                    "approved p99.9 clip inside the normalisation (counted below)."),
           "window_checks": chk,
           "crop": {"zero_based_trace_index_inclusive": [t0, t1], "cdp_inclusive": [int(cdp[t0]), int(cdp[t1])],
                    "zero_based_sample_inclusive": [s0, s1], "time_s": [s0 * DT_US / 1e6, s1 * DT_US / 1e6],
                    "image_layout": f"rows = time samples (top = {s0 * DT_US / 1e6:.3f} s), columns = traces (left = CDP {int(cdp[t0])})"},
           "crop_raw_stats": stats(A),
           "normalisation": {"formula": "A_norm = (clip(A, -p, p) + p) / (2p)", "p": p, "percentile": PCT,
                             "computed_over": "the 512x512 crop", "n_clipped_high": hi, "n_clipped_low": lo,
                             "pct_clipped": 100.0 * (hi + lo) / A.size, "zero_amplitude_maps_to": 0.5, "norm_stats": stats(An)},
           "trackA_noise": {"model": "additive white Gaussian in normalised space, one 512x512 realisation repeated on 3 channels, clip [0,1]",
                            "seed": SEED, "rng": "NumPy legacy MT19937 RandomState", "sigma255": SIGMA255, "sigma": sig,
                            "effective_noise_std": float(d.std()), "effective_noise_mean": float(d.mean()),
                            "pct_clipped": 100.0 * float(((noisy == 0) | (noisy == 1)).mean()),
                            "psnr_db_vs_reference": 10 * np.log10(1.0 / mse),
                            "snr_db_signal_var_over_noise_var": 10 * np.log10(float(np.var(ref - 0.5)) / float(np.var(d)))},
           "track_files": {"reference": "reference_chw3_512_float32.npy",
                           "A": {"target": fn_noisy, "reference": "reference_chw3_512_float32.npy"},
                           "field": {"target": "reference_chw3_512_float32.npy", "reference": "reference_chw3_512_float32.npy"}}}
    rec["files"] = {f: sha256(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f.endswith(".npy")}
    json.dump(rec, open(os.path.join(out, "preprocessing_record.json"), "w"), indent=1, default=float)
    print(json.dumps({k: rec[k] for k in ("window_checks", "crop", "normalisation", "trackA_noise", "files")}, indent=1, default=float))


if __name__ == "__main__":
    main()
