"""Model construction: original objects, counts, and equivalence of our wrapped decoder."""
import pytest
import torch

from dip import models
from dip.orig import shi_common


def _cfg(**k):
    return dict(k)


def test_param_counts():
    torch.manual_seed(0)
    assert models.n_trainable(models.build(_cfg(arch="decoder", ln_lambda=0, upsample="bilinear"))) == 1662339
    assert models.n_trainable(models.build(_cfg(arch="skip"))) == 2217831


@pytest.mark.parametrize("lam,up", [(0, "bilinear"), (1.4, "bilinear"), (0, "gaussian"), (1.8, "gaussian")])
def test_wrapped_equals_original(lam, up):
    """Same seed -> identical parameters and bit-identical output (CPU)."""
    torch.manual_seed(0)
    a = models.build_original_decoder(32, lam, up)
    torch.manual_seed(0)
    b = models.build_wrapped_decoder(32, lam, up, sigmas=models.CODE_SIGMAS if up == "gaussian" else None,
                                     estimator="svd")
    pa, pb = list(a.parameters()), list(b.parameters())
    assert len(pa) == len(pb) and all(torch.equal(x, y) for x, y in zip(pa, pb))
    z = torch.rand(1, 32, 4, 4, generator=torch.Generator().manual_seed(1))
    assert torch.equal(a(z), b(z))


def test_lipschitz_layer_count_and_bound():
    torch.manual_seed(0)
    net = models.build_original_decoder(32, 1.4, "bilinear")
    sn = models.lipschitz_layers(net)
    assert len(sn) == 12
    net(torch.rand(1, 32, 4, 4))
    for _, m in sn:
        w = m.module.weight.detach().view(m.module.weight.shape[0], -1).double()
        assert float(torch.linalg.svdvals(w)[0]) <= 1.4 * (1 + 1e-5)


def test_dpaper_sigmas_and_estimator():
    torch.manual_seed(0)
    net = models.build(dict(arch="decoder_wrapped", ln_lambda=2.0, upsample="gaussian",
                            sigmas=[0.5] * 5, sn_estimator="power", n_power_iter=1))
    g = [m for m in net.modules() if isinstance(m, shi_common().gaussian)]
    k = torch.from_numpy(shi_common().get_kernel(5, 0.5)).float()
    assert len(g) == 5 and all(torch.equal(m.upsampler_.weight.data[7, 0], k) for m in g)
    assert abs(float(k.sum()) - 1) < 1e-6
    sn = models.lipschitz_layers(net)
    assert len(sn) == 12 and all(m.estimator == "power" for _, m in sn)


def test_output_shape():
    torch.manual_seed(0)
    net = models.build(dict(arch="decoder", ln_lambda=0, upsample="gaussian"))
    assert net(torch.rand(1, 32, 2, 3)).shape == (1, 3, 64, 96)
