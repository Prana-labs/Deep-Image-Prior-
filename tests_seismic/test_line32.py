"""CPU tests for Part B (USGS line 32, crop C1). Added 2026-11-29.

L1  Track A loader: SHA-256 verified, grayscale, target = reference + added noise, metadata says ground truth
L2  Track B loader: target == reference exactly (no added noise), metadata says NOT ground truth
L3  loader refuses a modified file and a record reporting bad samples in the crop
L4  prepared crop == independent per-sample decode of the raw SEG-Y (struct, not numpy) at 2,000 random positions,
    and the normalised reference == formula applied to the raw crop
L5  prepare script refuses a window containing zeroed water column and writes nothing
L6  runner works on both tracks (CPU, 64x64, few steps), run folders are named line32C1_trackA / _trackB,
    and the Marmousi2 path is unchanged (image name marmousi2_A)
Run from seismic_DIP/:  DIP_ROOT=<folder with original_repo> python -m pytest -q tests_seismic/test_line32.py
"""
import glob
import json
import os
import runpy
import shutil
import struct
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, SD)
from seismic_dip import data_line32, seismic_runner  # noqa: E402

L32 = os.path.join(SD, "Line32_Research")
PROC = os.path.join(L32, "dataset", "processed", "C1")
RAW = os.path.join(L32, "dataset", "raw", "CSDS32_1.SGY")
PREP = os.path.join(L32, "scripts", "prepare_line32.py")
CFG = os.path.join(SD, "baseline_code_snapshot", "configs")
MARM = os.path.join(SD, "Marmousi2_Research", "dataset", "processed")


def test_trackA_loader():
    ref, tgt, info = data_line32.load(PROC, "A")
    assert ref.shape == tgt.shape == (3, 512, 512) and ref.dtype == tgt.dtype == np.float32
    assert np.array_equal(tgt[0], tgt[1]) and np.array_equal(tgt[0], tgt[2])
    assert not np.array_equal(ref, tgt)
    d = tgt.astype(np.float64) - ref
    assert 0.09 < d.std() < 0.1
    assert info["reference_is_ground_truth"] is True and info["image_tag"] == "line32C1_trackA"


def test_trackB_loader():
    ref, tgt, info = data_line32.load(PROC, "field")
    assert np.array_equal(ref, tgt)
    assert info["reference_is_ground_truth"] is False and info["image_tag"] == "line32C1_trackB"
    with pytest.raises(RuntimeError):
        data_line32.load(PROC, "B")


def test_loader_refuses_modified_and_bad_record(tmp_path):
    d = tmp_path / "C1"
    shutil.copytree(PROC, d)
    a = np.load(d / "trackA_noisy_gray_repeated_s0_sigma25_chw3.npy")
    a[0, 0, 0] = 0.5
    np.save(d / "trackA_noisy_gray_repeated_s0_sigma25_chw3.npy", a)
    with pytest.raises(RuntimeError, match="SHA-256"):
        data_line32.load(str(d), "A")
    data_line32.load(str(d), "field")                 # untouched files still load
    rec = json.load(open(d / "preprocessing_record.json"))
    rec["window_checks"]["n_corrupt_in_window"] = 1
    json.dump(rec, open(d / "preprocessing_record.json", "w"))
    with pytest.raises(RuntimeError, match="bad samples"):
        data_line32.load(str(d), "field")


def ibm_struct(word):
    sign = -1.0 if word >> 31 else 1.0
    return sign * ((word & 0xFFFFFF) / float(1 << 24)) * 16.0 ** (((word >> 24) & 0x7F) - 64)


def test_crop_matches_independent_decode():
    rec = json.load(open(os.path.join(PROC, "preprocessing_record.json")))
    t0, _ = rec["crop"]["zero_based_trace_index_inclusive"]
    s0, _ = rec["crop"]["zero_based_sample_inclusive"]
    A = np.load(os.path.join(PROC, "crop_raw_float64.npy"))
    rng = np.random.default_rng(1)
    with open(RAW, "rb") as f:
        for r, c in rng.integers(0, 512, size=(2000, 2)):
            f.seek(3600 + (t0 + c) * (240 + 4 * 3000) + 240 + 4 * (s0 + r))
            assert ibm_struct(struct.unpack(">I", f.read(4))[0]) == A[r, c]
        f.seek(3600 + t0 * (240 + 4 * 3000) + 20)
        assert struct.unpack(">i", f.read(4))[0] == rec["crop"]["cdp_inclusive"][0]
    p = rec["normalisation"]["p"]
    ref = np.load(os.path.join(PROC, "reference_gray_512_float32.npy"))
    assert np.array_equal(ref, ((np.clip(A, -p, p) + p) / (2 * p)).astype(np.float32))


def test_prepare_refuses_water_column(tmp_path, monkeypatch):
    root = tmp_path / "L"
    (root / "dataset" / "raw").mkdir(parents=True)
    os.symlink(RAW, root / "dataset" / "raw" / "CSDS32_1.SGY")
    g = runpy.run_path(PREP, run_name="not_main")
    g["CROPS"]["BAD"] = (4000, 4511, 0, 511)          # deep-water part: zeroed water column at the top
    monkeypatch.setattr(sys, "argv", ["prepare_line32.py", str(root), "--crop", "BAD"])
    with pytest.raises(SystemExit) as e:
        g["main"]()
    assert e.value.code == 3
    assert not (root / "dataset" / "processed" / "BAD").exists()


@pytest.mark.parametrize("variant,tag", [("A", "line32C1_trackA"), ("field", "line32C1_trackB")])
def test_runner_line32(variant, tag, tmp_path):
    cfg = yaml.safe_load(open(os.path.join(CFG, "Dpaper.yaml")))
    run_dir, summ = seismic_runner.run(cfg, PROC, 0, 12, str(tmp_path), variant=variant, monitor_mode="fast", workers=0,
                                       device="cpu", crop=64, ssim_every=5, check_resources=False, progress_every=0)
    assert f"_{tag}_crop64_" in os.path.basename(run_dir)
    meta = json.load(open(glob.glob(os.path.join(run_dir, "*.json"))[0])) if False else None
    log = np.loadtxt(os.path.join(run_dir, "log.csv"), delimiter=",", skiprows=1)
    assert log.shape[0] == 12
    if variant == "field":
        assert np.array_equal(log[:, 3], log[:, 4])     # PSNR vs reference == PSNR vs target: a fit measure only


def test_marmousi2_path_unchanged(tmp_path):
    cfg = yaml.safe_load(open(os.path.join(CFG, "A1.yaml")))
    run_dir, _ = seismic_runner.run(cfg, MARM, 0, 3, str(tmp_path), variant="A", monitor_mode="fast", workers=0,
                                    device="cpu", crop=64, check_resources=False, progress_every=0)
    assert "_marmousi2_A_crop64_" in os.path.basename(run_dir)
