"""Loads the prepared Marmousi2 arrays and verifies them against preprocessing_record.json."""
import hashlib
import json
import os

import numpy as np

CLEAN = "clean_chw3_512_float32.npy"
NOISY = {"A": "noisy_A_gray_repeated_s0_sigma25_chw3.npy",
         "B": "noisy_B_original_per_channel_s0_sigma25_chw3.npy"}


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(processed_dir, variant="A", crop=None):
    """Returns clean (3,H,W) float32, noisy (3,H,W) float32, info dict. Refuses on hash mismatch.

    crop=k keeps the top-left k x k block (CPU tests only)."""
    rec = json.load(open(os.path.join(processed_dir, "preprocessing_record.json")))
    out = {}
    for key, name in (("clean", CLEAN), ("noisy", NOISY[variant])):
        p = os.path.join(processed_dir, name)
        h = _sha(p)
        if h != rec["files"][name]:
            raise RuntimeError(f"SHA-256 mismatch for {name}: {h} != {rec['files'][name]}")
        out[key] = (np.load(p), h, name)
    clean, noisy = out["clean"][0], out["noisy"][0]
    assert clean.shape == noisy.shape and clean.dtype == noisy.dtype == np.float32
    assert np.array_equal(clean[0], clean[1]) and np.array_equal(clean[0], clean[2])
    if variant == "A":
        assert np.array_equal(noisy[0], noisy[1]) and np.array_equal(noisy[0], noisy[2])
    if crop:
        clean = np.ascontiguousarray(clean[:, :crop, :crop])
        noisy = np.ascontiguousarray(noisy[:, :crop, :crop])
    info = dict(dataset="Marmousi2 SYNTHETIC.segy", noise_variant=variant,
                clean_file=out["clean"][2], clean_sha256=out["clean"][1],
                noisy_file=out["noisy"][2], noisy_sha256=out["noisy"][1],
                normalisation_p=rec["normalisation"]["p"], crop=rec["crop"],
                noise=rec["noise"][variant], source_sha256=rec["source_sha256"], test_crop=crop)
    return clean, noisy, info
