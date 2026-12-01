"""Part B loader: USGS line 32 crops prepared by Line32_Research/scripts/prepare_line32.py. (Added 2026-11-29.)

Tracks (never mixed):
  variant "A"     Track A: target = Gaussian-noised crop (sigma 25/255, seed 0); reference = the normalised crop.
  variant "field" Track B: target = the normalised field crop itself (no added noise); the reference slot holds the
                  SAME array only because the runner needs one. Any 'PSNR vs reference' in Track B therefore measures
                  fit to the input, not quality, and must not be reported as denoising quality.
Data handling: this loader never interpolates, replaces or filters. It verifies every file's SHA-256 against the
preprocessing record, re-checks the record's window checks (no corrupt, zeroed, early-ending or dead traces in the
crop), and asserts finite values in [0, 1] with identical channels. Any failure raises RuntimeError.
Same return contract as data_seismic.load: (clean_or_reference (3,H,W) float32, target (3,H,W) float32, info).
"""
import json
import os

import numpy as np

from .data_seismic import _sha

TRACKS = {"A": "Track A (controlled Gaussian noise)", "field": "Track B (original field data, no added noise)"}


def is_line32(processed_dir):
    p = os.path.join(processed_dir, "preprocessing_record.json")
    return os.path.exists(p) and json.load(open(p)).get("loader") == "line32"


def load(processed_dir, variant="A", crop=None):
    if variant not in TRACKS:
        raise RuntimeError(f"line-32 variant must be one of {sorted(TRACKS)}, got {variant!r}")
    rec = json.load(open(os.path.join(processed_dir, "preprocessing_record.json")))
    wc = rec["window_checks"]
    if not (wc["n_corrupt_in_window"] == 0 and wc["n_exact_zero_in_window"] == 0 and wc["n_dead_traces_in_window"] == 0
            and wc["n_traces_ending_inside_or_above_window"] == 0 and wc["n_traces_starting_inside_window"] == 0):
        raise RuntimeError(f"preprocessing record reports bad samples in the crop: {wc}")
    files = rec["track_files"][variant]
    arrs = {}
    for key in ("reference", "target"):
        name = files[key]
        p = os.path.join(processed_dir, name)
        h = _sha(p)
        if h != rec["files"][name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}: {h} != {rec['files'][name]}")
        arrs[key] = (np.load(p), h, name)
    ref, tgt = arrs["reference"][0], arrs["target"][0]
    for a in (ref, tgt):
        if not (a.dtype == np.float32 and a.shape == ref.shape and a.ndim == 3 and a.shape[0] == 3):
            raise RuntimeError(f"unexpected array {a.dtype} {a.shape}")
        if not (np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1):
            raise RuntimeError("values must be finite and in [0, 1]")
        if not (np.array_equal(a[0], a[1]) and np.array_equal(a[0], a[2])):
            raise RuntimeError("channels must be identical (grayscale repeated)")
    if variant == "field" and not np.array_equal(ref, tgt):
        raise RuntimeError("Track B target must equal the field crop exactly")
    if variant == "A" and np.array_equal(ref, tgt):
        raise RuntimeError("Track A target must contain the added noise")
    if crop:
        ref = np.ascontiguousarray(ref[:, :crop, :crop])
        tgt = np.ascontiguousarray(tgt[:, :crop, :crop])
    info = dict(dataset=rec["dataset"], loader="line32", crop_id=rec["crop_id"], track=TRACKS[variant], noise_variant=variant,
                image_tag=f"line32{rec['crop_id']}_{'trackA' if variant == 'A' else 'trackB'}",
                clean_file=arrs["reference"][2], clean_sha256=arrs["reference"][1],
                noisy_file=arrs["target"][2], noisy_sha256=arrs["target"][1],
                normalisation_p=rec["normalisation"]["p"], crop=rec["crop"],
                noise=rec["trackA_noise"] if variant == "A" else "none (field data as recorded)",
                source_sha256=rec["source_sha256"], test_crop=crop,
                reference_is_ground_truth=variant == "A")
    return ref, tgt, info
