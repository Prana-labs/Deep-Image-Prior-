"""Read-only inspection of one or more SEG-Y files (dataset of Part B). Never modifies the input files.

For each file: size, SHA-256, textual header (EBCDIC or ASCII), binary header, trace count, ranges of key trace-header
fields, amplitude statistics, dead (all-zero) traces, and a quick-look image of the whole section.
Supports sample formats 1 (IBM float), 2 (int32), 3 (int16), 5 (IEEE float), 8 (int8). Big-endian (standard SEG-Y).
Writes <out>/inspection_<name>.json, textual_header_<name>.txt, quicklook_<name>.png.
Usage: python inspect_segy.py <out_dir> <file.sgy> [<file2.sgy> ...]
"""
import codecs
import datetime as dt
import hashlib
import json
import os
import sys

import numpy as np

FMT = {1: (">u4", "ibm"), 2: (">i4", None), 3: (">i2", None), 5: (">f4", None), 8: ("i1", None)}
# (name, byte offset (0-based), dtype) -- SEG-Y rev 1 trace header positions
TH = [("tracl", 0, ">i4"), ("tracr", 4, ">i4"), ("fldr", 8, ">i4"), ("tracf", 12, ">i4"), ("ep", 16, ">i4"),
      ("cdp", 20, ">i4"), ("cdpt", 24, ">i4"), ("trid", 28, ">i2"), ("offset", 36, ">i4"), ("scalco", 70, ">i2"),
      ("sx", 72, ">i4"), ("sy", 76, ">i4"), ("gx", 80, ">i4"), ("gy", 84, ">i4"), ("delrt", 108, ">i2"),
      ("ns", 114, ">u2"), ("dt", 116, ">u2"), ("cdpx", 180, ">i4"), ("cdpy", 184, ">i4"), ("sp", 196, ">i4")]
BH = [("job_id", 0, ">i4"), ("line_number", 4, ">i4"), ("reel_number", 8, ">i4"), ("traces_per_ensemble", 12, ">i2"),
      ("aux_traces", 14, ">i2"), ("sample_interval_us", 16, ">u2"), ("samples_per_trace", 20, ">u2"),
      ("format_code", 24, ">u2"), ("ensemble_fold", 26, ">i2"), ("trace_sorting", 28, ">i2"),
      ("measurement_system", 54, ">i2"), ("segy_revision", 300, ">u2"), ("fixed_length_flag", 302, ">i2"),
      ("n_extended_text_headers", 304, ">i2")]


def ibm2f(u):
    u = u.astype(np.uint32)
    sign = np.where(u >> 31, -1.0, 1.0)
    expo = ((u >> 24) & 0x7F).astype(np.int64) - 64
    mant = (u & 0x00FFFFFF).astype(np.float64) / float(1 << 24)
    return sign * mant * np.power(16.0, expo)


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def inspect(path, out):
    name = os.path.splitext(os.path.basename(path))[0]
    size = os.path.getsize(path)
    mm = np.memmap(path, dtype="u1", mode="r")
    t = bytes(mm[:3200])
    ebcdic = t[:1] != b"C"
    text = codecs.decode(t, "cp500") if ebcdic else t.decode("ascii", "replace")
    lines = [text[i:i + 80] for i in range(0, 3200, 80)]
    open(os.path.join(out, f"textual_header_{name}.txt"), "w").write("\n".join(lines) + "\n")
    bh = {k: int(np.frombuffer(bytes(mm[3200 + o:3200 + o + np.dtype(d).itemsize]), d)[0]) for k, o, d in BH}
    n_ext = max(bh["n_extended_text_headers"], 0) if bh["segy_revision"] else 0
    start = 3600 + 3200 * n_ext
    fmt = bh["format_code"]
    if fmt not in FMT:
        raise SystemExit(f"{path}: unsupported sample format {fmt}")
    sd, conv = FMT[fmt]
    ns = bh["samples_per_trace"]
    first_ns = int(np.frombuffer(bytes(mm[start + 114:start + 116]), ">u2")[0])
    if first_ns and first_ns != ns:
        print(f"note: binary header ns={ns}, first trace header ns={first_ns}; using the trace header value")
        ns = first_ns
    tl = 240 + np.dtype(sd).itemsize * ns
    ntr, rem = divmod(size - start, tl)
    rec = np.dtype([("h", "u1", 240), ("d", sd, ns)])
    tr = np.memmap(path, dtype=rec, mode="r", offset=start, shape=(ntr,))
    hdr = {}
    raw_h = np.asarray(tr["h"])
    for k, o, d in TH:
        w = np.dtype(d).itemsize
        hdr[k] = np.frombuffer(np.ascontiguousarray(raw_h[:, o:o + w]).tobytes(), d).astype(np.int64)
    data = np.asarray(tr["d"])
    data = ibm2f(data) if conv == "ibm" else data.astype(np.float64)
    absd = np.abs(data)
    dead = np.where(absd.max(1) == 0)[0]
    res = {
        "file": os.path.basename(path), "bytes": size, "sha256": sha256(path),
        "inspected": dt.datetime.now().isoformat(timespec="seconds"), "textual_header_encoding": "EBCDIC" if ebcdic else "ASCII",
        "textual_header_lines_mentioning_line": [l.strip() for l in lines if "LINE" in l.upper() or "16-81" in l or "16_81" in l or "1681" in l],
        "binary_header": bh, "n_traces": int(ntr), "trailing_bytes": int(rem), "samples_per_trace": ns,
        "sample_interval_us": bh["sample_interval_us"], "record_length_s": ns * bh["sample_interval_us"] / 1e6,
        "trace_header_ranges": {k: [int(v.min()), int(v.max()), int(len(np.unique(v)))] for k, v in hdr.items()},
        "trace_header_monotonic": {k: bool(np.all(np.diff(hdr[k]) >= 0) or np.all(np.diff(hdr[k]) <= 0)) for k in ("tracl", "cdp", "sp", "ep")},
        "amplitude": {"min": float(data.min()), "max": float(data.max()), "mean": float(data.mean()), "std": float(data.std()),
                      "p99_9_abs": float(np.percentile(absd, 99.9)), "p99_abs": float(np.percentile(absd, 99)),
                      "frac_exact_zero": float((data == 0).mean()), "n_nan": int(np.isnan(data).sum())},
        "dead_traces": {"n": int(len(dead)), "first_indices": dead[:50].tolist()},
        "rms_per_trace_quartiles": np.percentile(np.sqrt((data ** 2).mean(1)), [0, 25, 50, 75, 100]).tolist(),
    }
    json.dump(res, open(os.path.join(out, f"inspection_{name}.json"), "w"), indent=1)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        p = np.percentile(absd, 99) or 1.0
        fig, ax = plt.subplots(figsize=(min(24, 4 + ntr / 400), 7))
        ax.imshow(data.T, cmap="gray", vmin=-p, vmax=p, aspect="auto",
                  extent=[0, ntr, ns * bh["sample_interval_us"] / 1e3, 0])
        ax.set_xlabel("trace index (0-based)"); ax.set_ylabel("time (ms)")
        ax.set_title(f"{os.path.basename(path)}: {ntr} traces x {ns} samples, clip ±p99 |A|")
        fig.tight_layout(); fig.savefig(os.path.join(out, f"quicklook_{name}.png"), dpi=90); plt.close(fig)
    except Exception as e:  # figure is optional
        print("quicklook failed:", e)
    return res


if __name__ == "__main__":
    out = sys.argv[1]
    os.makedirs(out, exist_ok=True)
    for f in sys.argv[2:]:
        r = inspect(f, out)
        print(json.dumps({k: r[k] for k in ("file", "bytes", "sha256", "n_traces", "samples_per_trace", "sample_interval_us",
                                            "trailing_bytes", "textual_header_lines_mentioning_line")}, indent=1))
