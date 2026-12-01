"""Spectral-norm estimators and the Lipschitz wrapper."""
import numpy as np
import pytest
import torch
import torch.nn as nn

from dip import spectral
from dip.orig import shi_common

SHAPES = [(128, 288), (128, 1152), (64, 64), (3, 128)]


@pytest.mark.parametrize("shape", SHAPES)
def test_exact_estimators_vs_fp64(shape):
    g = torch.Generator().manual_seed(0)
    M = torch.randn(*shape, generator=g) * 0.05
    ref = np.linalg.svd(M.double().numpy(), compute_uv=False)[0]
    for name, f in spectral.ESTIMATORS.items():
        rel = abs(float(f(M)) - ref) / ref
        print(shape, name, "rel err", rel)
        assert rel < 2e-6, name


def test_power_iteration_converges():
    g = torch.Generator().manual_seed(0)
    M = torch.randn(128, 1152, generator=g)
    ref = float(torch.linalg.svdvals(M.double())[0])
    u = torch.nn.functional.normalize(torch.randn(128, generator=g), dim=0)
    s, _ = spectral.power_iteration(M, u, 300)
    assert abs(float(s) - ref) / ref < 1e-4


def _conv(seed):
    torch.manual_seed(seed)
    c = nn.Conv2d(128, 128, 3, padding=1)
    nn.init.kaiming_uniform_(c.weight, a=0, mode="fan_in")
    return c


@pytest.mark.parametrize("lam", [1.0, 1.4, 1.8, 2.0, 3.0])
def test_svd_wrapper_identical_to_original(lam):
    SN = shi_common().SpectralNorm
    a, b = SN(_conv(3), lam), spectral.SpectralNormEst(_conv(3), lam, "svd")
    x = torch.randn(1, 128, 16, 16, generator=torch.Generator().manual_seed(1))
    ya, yb = a(x), b(x)
    assert torch.equal(a.module.weight, b.module.weight)
    assert torch.equal(ya, yb)


@pytest.mark.parametrize("est", ["svd", "svdvals", "eigh"])
@pytest.mark.parametrize("lam", [0.5, 1.4, 2.0])
def test_normalised_norm_bounded(est, lam):
    m = spectral.SpectralNormEst(_conv(4), lam, est)
    m(torch.zeros(1, 128, 8, 8))
    w = m.module.weight.view(128, -1).double()
    s = float(torch.linalg.svdvals(w)[0])
    s_raw = float(torch.linalg.svdvals(m.module.weight_bar.view(128, -1).double())[0])
    assert s <= lam * (1 + 1e-5) + 1e-12
    if s_raw > lam:
        assert abs(s - lam) / lam < 1e-5
    else:
        assert abs(s - s_raw) < 1e-6


def test_gradient_flows_through_weight_not_sigma():
    m = spectral.SpectralNormEst(_conv(5), 1.0, "eigh")
    m(torch.randn(1, 128, 8, 8)).sum().backward()
    assert m.module.weight_bar.grad is not None and torch.isfinite(m.module.weight_bar.grad).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_estimators_on_gpu():
    M = torch.randn(128, 1152, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    ref = float(torch.linalg.svdvals(M.double().cpu())[0])
    for name, f in spectral.ESTIMATORS.items():
        rel = abs(float(f(M)) - ref) / ref
        print("GPU", name, "rel err vs fp64", rel)
        assert rel < 1e-5, name
