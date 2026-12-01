"""End-to-end runner on a CPU crop; loop semantics vs a literal transcription of the original."""
import json
import os

import numpy as np
import pytest
import torch

from dip import data, metrics, models, runner

CFG_DIR = os.path.join(os.path.dirname(__file__), "..", "configs")


@pytest.mark.parametrize("name", ["A1", "A2", "B14", "C", "Dcode", "Dpaper"])
def test_runner_smoke(tmp_path, name):
    cfg = runner.load_cfg(os.path.join(CFG_DIR, name + ".yaml"))
    d, s = runner.run(cfg, "image_F16_512rgb", 0, 12, str(tmp_path), "fast", workers=0, device="cpu",
                      max_side=64, ssim_every=5, check_resources=False)
    for f in ["config.json", "env.json", "log.csv", "summary.json", "final.npy", "final.png",
              "oracle_best.png", "noisy.png", "DONE"]:
        assert os.path.exists(os.path.join(d, f)), f
    log = np.loadtxt(os.path.join(d, "log.csv"), delimiter=",", skiprows=1)
    assert log.shape == (12, len(runner.LOG_COLS))
    assert np.isfinite(log[:, 2]).all() and np.isfinite(log[:, 7:15]).all()
    assert log[0, 2] > log[-1, 2] or name == "A2"


def _literal_original_loop(seed, iters, max_side, lam):
    """Transcription of denoising.py closure + utils.optimize (adam), on CPU."""
    data.seed_all(seed)
    img_np = data.load_clean("image_F16_512rgb")[:, :max_side, :max_side].copy()
    img_noisy_np = data.make_noisy(img_np, 25)
    net_input = data.make_input(dict(method="fourier", var=1, scale=32), 32, max_side, max_side)
    net = models.build_original_decoder(32, lam, "bilinear")
    mse = torch.nn.MSELoss()
    y = torch.from_numpy(img_noisy_np)[None]
    optimizer = torch.optim.Adam(net.parameters(), lr=0.001)
    losses, psnrs, last_net, psrn_noisy_last, i = [], [], None, 0, 0
    for j in range(iters):
        optimizer.zero_grad()
        out = net(net_input)
        total_loss = mse(out, y)
        total_loss.backward()
        o = out.detach().cpu().numpy()[0]
        psrn_noisy = metrics.psnr(img_noisy_np, o)
        psnrs.append(metrics.psnr(img_np, o)); losses.append(total_loss.item())
        if i % 100:
            if psrn_noisy - psrn_noisy_last < -5:
                for new_param, net_param in zip(last_net, net.parameters()):
                    net_param.data.copy_(new_param)
            else:
                last_net = [x.detach().cpu() for x in net.parameters()]
                psrn_noisy_last = psrn_noisy
                i += 1
        else:
            i += 1
        optimizer.step()
    return np.array(losses), np.array(psnrs)


@pytest.mark.parametrize("lam", [0, 1.4])
def test_loop_bitwise_equals_original_semantics_cpu(tmp_path, lam):
    cfg = runner.load_cfg(os.path.join(CFG_DIR, "B14.yaml" if lam else "A1.yaml"))
    d, _ = runner.run(cfg, "image_F16_512rgb", 0, 25, str(tmp_path), "none", workers=0, device="cpu",
                      max_side=64, check_resources=False)
    log = np.loadtxt(os.path.join(d, "log.csv"), delimiter=",", skiprows=1)
    l0, p0 = _literal_original_loop(0, 25, 64, lam)
    assert np.array_equal(log[:, 2], l0) and np.array_equal(log[:, 3], p0)


def test_never_overwrites(tmp_path):
    cfg = runner.load_cfg(os.path.join(CFG_DIR, "A1.yaml"))
    kw = dict(monitor_mode="none", workers=0, device="cpu", max_side=64, check_resources=False)
    d1, _ = runner.run(cfg, "image_F16_512rgb", 0, 2, str(tmp_path), **kw)
    before = open(os.path.join(d1, "log.csv")).read()
    try:
        d2, _ = runner.run(cfg, "image_F16_512rgb", 0, 2, str(tmp_path), **kw)
        assert d2 != d1
    except FileExistsError:
        pass
    assert open(os.path.join(d1, "log.csv")).read() == before
