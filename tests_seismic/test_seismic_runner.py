"""CPU tests for the seismic extension (no GPU, small crop).

T1  seismic runner == baseline runner (same inputs), bit-identical logs, for A1, B14, C, Dpaper
T2  interrupted + resumed run == uninterrupted run, bit-identical (log, final, spectral norms)
T3  data loader refuses a modified file
T4  GPU / SSD guard logic
Run from seismic_DIP/:  DIP_ROOT=<folder with original_repo> python -m pytest -q tests_seismic
"""
import json
import os
import shutil
import sys

import numpy as np
import pytest
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SD = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, SD)
from seismic_dip import data_seismic, guards, seismic_runner  # noqa: E402
from dip import data as base_data, runner as base_runner  # noqa: E402

PROC = os.path.join(SD, "Marmousi2_Research", "dataset", "processed")
CFG = os.path.join(SD, "baseline_code_snapshot", "configs")
CROP, IT = 64, 30


def cfg(name):
    return yaml.safe_load(open(os.path.join(CFG, f"{name}.yaml")))


def log_of(run_dir):
    a = np.loadtxt(os.path.join(run_dir, "log.csv"), delimiter=",", skiprows=1)
    return a[:, :16]  # drop wall-clock column


def same(a, b):
    return a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b)) and np.array_equal(a[~np.isnan(a)], b[~np.isnan(b)])


@pytest.mark.parametrize("name", ["A1", "A2", "B14", "C", "Dcode", "Dpaper"])
def test_matches_baseline_runner(name, tmp_path, monkeypatch):
    clean, noisy, _ = data_seismic.load(PROC, "A", CROP)
    monkeypatch.setattr(base_data, "load_clean", lambda *a, **k: clean.copy())
    monkeypatch.setattr(base_data, "make_noisy", lambda img, s: noisy.copy())
    rb, sb = base_runner.run(cfg(name), "seis", 0, IT, str(tmp_path / "base"), monitor_mode="fast", workers=0,
                             device="cpu", check_resources=False)
    rs, ss = seismic_runner.run(cfg(name), PROC, 0, IT, str(tmp_path / "seis"), "A", "fast", 0, "cpu",
                                crop=CROP, check_resources=False, sn_every=5)
    assert same(log_of(rb), log_of(rs))
    assert np.array_equal(np.load(os.path.join(rb, "final.npy")), np.load(os.path.join(rs, "final.npy")))
    assert sb["final_psnr"] == ss["final_psnr"] and sb["n_params"] == ss["n_params"]
    assert os.path.exists(os.path.join(rs, "spectral_norms.csv"))


@pytest.mark.parametrize("name", ["Dpaper", "B14", "A2"])
def test_resume_is_bit_identical(name, tmp_path):
    c = cfg(name)
    kw = dict(crop=CROP, check_resources=False, sn_every=5, ckpt_every=10)
    full, sf = seismic_runner.run(c, PROC, 0, IT, str(tmp_path / "full"), "A", "fast", 0, "cpu", **kw)
    part, info = seismic_runner.run(c, PROC, 0, IT, str(tmp_path / "part"), "A", "fast", 0, "cpu", stop_after=15, **kw)
    assert info == {"interrupted_at": 15}
    ck = os.path.join(part, "checkpoints", "ckpt_step000009.pt")
    assert os.path.exists(ck) and not os.path.exists(os.path.join(part, "DONE"))
    res, sr = seismic_runner.run(c, PROC, 0, IT, str(tmp_path / "part"), "A", "fast", 0, "cpu", resume=ck, **kw)
    assert res == part and sr["resumed"]
    assert same(log_of(full), log_of(res))
    assert np.array_equal(np.load(os.path.join(full, "final.npy")), np.load(os.path.join(res, "final.npy")))
    a = np.loadtxt(os.path.join(full, "spectral_norms.csv"), delimiter=",", skiprows=1)
    b = np.loadtxt(os.path.join(res, "spectral_norms.csv"), delimiter=",", skiprows=1)
    assert same(a, b)
    assert sf["final_psnr"] == sr["final_psnr"]
    pr = json.load(open(os.path.join(res, "progress.json")))
    assert pr["step"] == IT - 1 and pr["resumed"] is True


def test_loader_refuses_modified_file(tmp_path):
    d = tmp_path / "proc"
    shutil.copytree(PROC, d)
    f = d / data_seismic.CLEAN
    os.chmod(f, 0o644)
    a = np.load(f)
    a[0, 0, 0] += 1e-3
    np.save(f, a)
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        data_seismic.load(str(d), "A")


def test_loader_variant_a_is_grayscale():
    clean, noisy, info = data_seismic.load(PROC, "A")
    assert clean.shape == noisy.shape == (3, 512, 512)
    assert np.array_equal(noisy[0], noisy[1]) and np.array_equal(noisy[1], noisy[2])
    assert info["noise_variant"] == "A"


def _st(util, used, apps):
    return lambda: dict(util=util, used_MiB=used, total_MiB=49140.0, apps=apps)


def test_gpu_guard_policy():
    idle_foreign = [dict(pid=1, mem_MiB=3934.0, user="someone_else")]
    ok, st = guards.check_gpu(status_fn=_st(0, 4171, idle_foreign), samples=2, interval_s=0)
    assert ok, st["reasons"]
    ok, st = guards.check_gpu(status_fn=_st(85, 20000, idle_foreign), samples=2, interval_s=0)
    assert not ok and "busy" in st["reasons"][0]
    ok, st = guards.check_gpu(status_fn=_st(0, 45000, idle_foreign), samples=2, interval_s=0)
    assert not ok and "free GPU memory" in st["reasons"][0]
    ok, st = guards.check_gpu(status_fn=_st(25, 4000, []), samples=2, interval_s=0)   # busy, no foreign process
    assert not ok and "busy" in st["reasons"][0]
    ok, st = guards.check_gpu(status_fn=_st(19, 4000, []), samples=2, interval_s=0)
    assert ok


def test_gpu_guard_override(monkeypatch):
    busy = _st(93, 15018, [dict(pid=1, mem_MiB=10824.0, user="someone_else")])
    monkeypatch.delenv("SEISMIC_GPU_MAX_UTIL", raising=False)
    ok, st = guards.check_gpu(status_fn=busy, samples=2, interval_s=0)
    assert not ok and st["max_util_pct"] == 20.0
    monkeypatch.setenv("SEISMIC_GPU_MAX_UTIL", "101")
    ok, st = guards.check_gpu(status_fn=busy, samples=2, interval_s=0)
    assert ok and st["max_util_pct"] == 101.0
    ok, st = guards.check_gpu(status_fn=_st(93, 45000, []), samples=2, interval_s=0)
    assert not ok and "free GPU memory" in st["reasons"][0]   # memory rule always stays


def test_ssd_guard(tmp_path):
    ok, st = guards.check_ssd(str(tmp_path), need_bytes=1)
    assert st["free_after_GiB"] == pytest.approx(st["free_GiB"], abs=1e-6)
    ok2, _ = guards.check_ssd(str(tmp_path), need_bytes=int(st["free_GiB"] * 2**30))
    assert not ok2
