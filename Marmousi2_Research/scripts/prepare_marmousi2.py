"""Marmousi2 SYNTHETIC.segy -> approved 512x512 DIP input (clean reference + noisy inputs).

Approved decisions (user, 2026-11-28):
  traces 1,105-1,616 and depth samples 100-611 (512 x 512); 3 channels by repetition;
  p = 99.9th percentile of |A| over the crop; A_norm = (clip(A, -p, p) + p) / (2p);
  provisional noise sigma = 25/255 in normalised space, fixed seed.

Indexing convention used here (documented, verified against trace headers):
  traces  = CDP numbers 1105..1616 (one-based, as stored in trace-header bytes 21-24)
            -> zero-based trace indices 1104..1615
  samples = zero-based sample indices 100..611 (sample k is depth k * 5 m)
            -> depth 500 m .. 3055 m

Usage: python prepare_marmousi2.py <research_root> [--seed 0] [--sigma255 25]
"""
import argparse, hashlib, json, os, struct, sys, codecs, datetime
import numpy as np

TR0, TR1 = 1105, 1616
S0, S1 = 100, 611
PCT = 99.9


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ibm2float64(u32):
    """IBM System/360 single precision -> float64 (exact)."""
    u = u32.astype(np.uint32)
    sign = np.where(u >> 31, -1.0, 1.0)
    expo = ((u >> 24) & 0x7F).astype(np.int64) - 64
    mant = (u & 0x00FFFFFF).astype(np.float64) / float(1 << 24)
    return sign * mant * np.power(16.0, expo)


def read_segy(path):
    raw = open(path, "rb").read()
    text = raw[:3200]
    text = codecs.decode(text, "cp500") if text[:1] != b"C" else text.decode("ascii", "replace")
    bh = raw[3200:3600]
    dt = struct.unpack(">H", bh[16:18])[0]
    ns = struct.unpack(">H", bh[20:22])[0]
    fmt = struct.unpack(">H", bh[24:26])[0]
    assert fmt == 1, f"expected IBM float (format 1), got {fmt}"
    tl = 240 + 4 * ns
    ntr, rem = divmod(len(raw) - 3600, tl)
    assert rem == 0, "file size is not a whole number of traces"
    hdr = {k: np.empty(ntr, np.int64) for k in ("tracl", "cdp", "sx", "ns", "dt", "scalco")}
    data = np.empty((ntr, ns), np.float64)
    for i in range(ntr):
        o = 3600 + i * tl
        th = raw[o:o + 240]
        hdr["tracl"][i] = struct.unpack(">i", th[0:4])[0]
        hdr["cdp"][i] = struct.unpack(">i", th[20:24])[0]
        hdr["scalco"][i] = struct.unpack(">h", th[70:72])[0]
        hdr["sx"][i] = struct.unpack(">i", th[72:76])[0]
        hdr["ns"][i] = struct.unpack(">H", th[114:116])[0]
        hdr["dt"][i] = struct.unpack(">H", th[116:118])[0]
        data[i] = ibm2float64(np.frombuffer(raw, ">u4", ns, o + 240))
    return text, dict(dt=dt, ns=ns, fmt=fmt, ntr=ntr), hdr, data


def stats(a):
    a = np.asarray(a, np.float64)
    return dict(min=float(a.min()), max=float(a.max()), mean=float(a.mean()), std=float(a.std()),
                abs_p99_9=float(np.percentile(np.abs(a), PCT)), n=int(a.size),
                n_exact_zero=int((a == 0).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma255", type=float, default=25.0)
    ap.add_argument("--segyio-path", default=None, help="optional path holding segyio for a cross-check")
    a = ap.parse_args()
    raw_p = os.path.join(a.root, "dataset/raw/SYNTHETIC.segy")
    out = os.path.join(a.root, "dataset/processed")
    os.makedirs(out, exist_ok=True)
    rep = {"created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "source_file": raw_p, "source_sha256": sha256(raw_p), "numpy": np.__version__,
           "python": sys.version.split()[0]}

    text, bh, hdr, data = read_segy(raw_p)
    open(os.path.join(out, "SYNTHETIC_textual_header.txt"), "w").write(
        "\n".join(text[i:i + 80] for i in range(0, 3200, 80)))
    rep["binary_header"] = bh
    rep["trace_header_checks"] = {
        "tracl_1_to_n": bool(np.array_equal(hdr["tracl"], np.arange(1, bh["ntr"] + 1))),
        "cdp_min": int(hdr["cdp"].min()), "cdp_max": int(hdr["cdp"].max()),
        "cdp_unique_sorted": bool(np.all(np.diff(hdr["cdp"]) > 0)),
        "ns_all_equal": bool(np.all(hdr["ns"] == bh["ns"])),
        "dt_all_equal": bool(np.all(hdr["dt"] == bh["dt"])),
        "sx_first_last": [int(hdr["sx"][0]), int(hdr["sx"][-1])],
        "scalco_unique": sorted(set(int(v) for v in hdr["scalco"])),
    }

    # independent reader cross-check
    if a.segyio_path:
        sys.path.insert(0, a.segyio_path)
        import segyio
        with segyio.open(raw_p, ignore_geometry=True) as f:
            ref = segyio.tools.collect(f.trace[:]).astype(np.float64)
            cdp_ref = np.array([f.header[i][segyio.TraceField.CDP] for i in range(f.tracecount)])
        rep["segyio_crosscheck"] = {
            "shape_equal": list(ref.shape) == list(data.shape),
            "max_abs_diff": float(np.max(np.abs(ref - data))),
            "float32_bitwise_equal": bool(np.array_equal(ref.astype(np.float32), data.astype(np.float32))),
            "cdp_equal": bool(np.array_equal(cdp_ref, hdr["cdp"])),
        }

    rep["full_section"] = stats(data)
    rep["full_section"]["shape_traces_x_samples"] = list(data.shape)
    # water layer check: leading exact zeros per trace (noise-free synthetic should be exactly 0 above the seabed)
    first_nz = np.argmax(data != 0, axis=1)
    rep["full_section"]["first_nonzero_sample_per_trace"] = {"min": int(first_nz.min()), "max": int(first_nz.max())}
    np.save(os.path.join(out, "full_section_traces_x_samples_float64.npy"), data)

    # crop by CDP number -> verify against headers
    # textual header C10: "CDP (multiplied by 1000)" -> header value = 1000 * CDP number
    assert np.all(hdr["cdp"] % 1000 == 0), "CDP header not a multiple of 1000"
    cdp_num = hdr["cdp"] // 1000
    rep["trace_header_checks"]["cdp_number_is_1_to_n"] = bool(np.array_equal(cdp_num, np.arange(1, bh["ntr"] + 1)))
    rep["trace_header_checks"]["tracl_first_last"] = [int(hdr["tracl"][0]), int(hdr["tracl"][-1])]
    i0 = int(np.flatnonzero(cdp_num == TR0)[0])
    i1 = int(np.flatnonzero(cdp_num == TR1)[0])
    crop_info = {"cdp_range_inclusive": [TR0, TR1], "zero_based_trace_index": [TR0 - 1, TR1 - 1],
                 "header_lookup_index_for_cdp": [i0, i1],
                 "sample_range_zero_based_inclusive": [S0, S1],
                 "depth_m": [S0 * bh["dt"] / 1000.0, S1 * bh["dt"] / 1000.0],
                 "depth_step_m": bh["dt"] / 1000.0, "trace_spacing_m": 6.25}
    t0, t1 = TR0 - 1, TR1 - 1
    assert (i0, i1) == (t0, t1), f"CDP lookup {i0},{i1} != one-based convention {t0},{t1}"
    crop_info["sx_first_last_trace_m"] = [hdr["sx"][t0] / 1000.0, hdr["sx"][t1] / 1000.0]
    A_ts = data[t0:t1 + 1, S0:S1 + 1]               # traces x samples
    A = A_ts.T.copy()                                # image rows = depth, cols = traces
    assert A.shape == (512, 512), A.shape
    crop_info["image_layout"] = "rows = depth samples (top = 500 m), columns = traces (left = CDP 1105)"
    rep["crop"] = crop_info
    rep["crop_raw_stats"] = stats(A)
    np.save(os.path.join(out, "crop_raw_float64.npy"), A)

    # normalisation
    p = float(np.percentile(np.abs(A), PCT))
    clipped_hi, clipped_lo = int((A > p).sum()), int((A < -p).sum())
    An = ((np.clip(A, -p, p) + p) / (2 * p))
    rep["normalisation"] = {
        "formula": "A_norm = (clip(A, -p, p) + p) / (2p); inverse A = 2p*A_norm - p (exact where |A|<=p)",
        "p": p, "percentile": PCT, "computed_over": "the 512x512 crop",
        "n_clipped_high": clipped_hi, "n_clipped_low": clipped_lo,
        "n_clipped_total": clipped_hi + clipped_lo,
        "pct_clipped": 100.0 * (clipped_hi + clipped_lo) / A.size,
        "zero_amplitude_maps_to": 0.5,
        "norm_stats": stats(An)}
    clean_gray = An.astype(np.float32)
    clean_chw = np.repeat(clean_gray[None], 3, axis=0)
    np.save(os.path.join(out, "clean_gray_512_float32.npy"), clean_gray)
    np.save(os.path.join(out, "clean_chw3_512_float32.npy"), clean_chw)

    # noise
    sig = a.sigma255 / 255.0
    rs = np.random.RandomState(a.seed)
    nA = rs.normal(scale=sig, size=(512, 512))                       # one realisation, repeated
    noisyA = np.clip(clean_gray + nA, 0, 1).astype(np.float32)
    noisyA_chw = np.repeat(noisyA[None], 3, axis=0)
    np.random.seed(a.seed)                                           # original get_noisy_image semantics
    noisyB_chw = np.clip(clean_chw + np.random.normal(scale=sig, size=clean_chw.shape), 0, 1).astype(np.float32)
    np.save(os.path.join(out, f"noisy_A_gray_repeated_s{a.seed}_sigma{int(a.sigma255)}_chw3.npy"), noisyA_chw)
    np.save(os.path.join(out, f"noisy_B_original_per_channel_s{a.seed}_sigma{int(a.sigma255)}_chw3.npy"), noisyB_chw)

    def nstats(noisy_chw, label):
        d = noisy_chw.astype(np.float64) - clean_chw
        mse = float(np.mean(d ** 2))
        sig_var = float(np.var(clean_chw.astype(np.float64) - 0.5))
        gray = (0.2989 * noisy_chw[0] + 0.5870 * noisy_chw[1] + 0.1140 * noisy_chw[2])
        dg = gray - 0.9999 * clean_gray
        return {"variant": label, "sigma_target": sig, "effective_noise_std": float(d.std()),
                "effective_noise_mean": float(d.mean()),
                "n_clipped_to_0": int((noisy_chw == 0).sum()),
                "n_clipped_to_1": int((noisy_chw == 1).sum()),
                "pct_clipped": 100.0 * float(((noisy_chw == 0) | (noisy_chw == 1)).mean()),
                "psnr_db_vs_clean": 10 * np.log10(1.0 / mse),
                "snr_db_signal_var_over_noise_var": 10 * np.log10(sig_var / float(np.var(d))),
                "noise_std_seen_by_grayscale_metrics": float(dg.std())}

    rep["noise"] = {"model": "additive white Gaussian in normalised [0,1] space, then clip to [0,1]",
                    "seed": a.seed, "sigma255": a.sigma255, "rng": "NumPy legacy MT19937",
                    "A": nstats(noisyA_chw, "A: one 512x512 realisation repeated on 3 channels (stays grayscale)"),
                    "B": nstats(noisyB_chw, "B: original get_noisy_image, independent noise per channel")}
    rep["alignment"] = {"clean_shape": list(clean_chw.shape), "noisyA_shape": list(noisyA_chw.shape),
                        "noisyB_shape": list(noisyB_chw.shape),
                        "same_shape": clean_chw.shape == noisyA_chw.shape == noisyB_chw.shape}

    rep["files"] = {f: sha256(os.path.join(out, f)) for f in sorted(os.listdir(out)) if f.endswith(".npy")}
    json.dump(rep, open(os.path.join(out, "preprocessing_record.json"), "w"), indent=1, default=float)
    print(json.dumps({k: rep[k] for k in ("binary_header", "trace_header_checks", "crop", "crop_raw_stats",
                                          "normalisation", "noise", "alignment") if k in rep}, indent=1, default=float))
    if "segyio_crosscheck" in rep:
        print("segyio:", rep["segyio_crosscheck"])
    print("full:", rep["full_section"])


if __name__ == "__main__":
    main()
