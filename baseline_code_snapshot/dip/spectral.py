"""Spectral-norm estimators and a Lipschitz-normalised conv wrapper (paper Eq. 5).

The ORIGINAL implementation (`shi_models.common.SpectralNorm`) computes, at every forward pass,
    sigma = torch.svd(W.view(out, -1).data, some=False, compute_uv=False)[1][0]
    W_used = W / max(1, sigma / lambda)            (sigma detached from the graph)
`SpectralNormEst(estimator="svd")` reproduces that bit-for-bit (verified in tests). The other
estimators exist for the separate H1 investigation and the D-paper configuration; they are
never substituted silently: the estimator is part of every run config.

Estimators of the largest singular value of the reshaped weight M (out × in·k·k):
  svd      original call torch.svd(..., some=False, compute_uv=False)        exact
  svdvals  torch.linalg.svdvals(M)[0]                                       exact
  eigh     sqrt(λ_max(M Mᵀ)) via torch.linalg.eigvalsh on the small Gram    exact (fp32 rounding)
  power    power iteration with persistent u (Miyato et al. 2018)           approximate
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def sigma_svd_original(M):
    return torch.svd(M, some=False, compute_uv=False)[1][0]


def sigma_svdvals(M):
    return torch.linalg.svdvals(M)[0]


def sigma_eigh(M):
    G = M @ M.T if M.shape[0] <= M.shape[1] else M.T @ M
    return torch.linalg.eigvalsh(G)[-1].clamp_min(0).sqrt()


def power_iteration(M, u, n_iter=1, eps=1e-12):
    """Returns (sigma, u_new). u: (out,) unit vector (warm start). sigma = uᵀ M v."""
    for _ in range(n_iter):
        v = F.normalize(M.T @ u, dim=0, eps=eps)
        u = F.normalize(M @ v, dim=0, eps=eps)
    return torch.dot(u, M @ v), u


ESTIMATORS = {"svd": sigma_svd_original, "svdvals": sigma_svdvals, "eigh": sigma_eigh}


class SpectralNormEst(nn.Module):
    """Drop-in equivalent of the original SpectralNorm with a selectable estimator.

    Same parameter layout (module.weight_bar), same normalisation expression and the same
    detached sigma as the original, so estimator="svd" is numerically identical to it.
    """

    def __init__(self, module, ln_lambda=2.0, estimator="svd", n_power_iter=1, u_seed=0):
        super().__init__()
        assert estimator in ("svd", "svdvals", "eigh", "power")
        self.module, self.estimator, self.n_power_iter = module, estimator, n_power_iter
        self.ln_lambda = torch.tensor(ln_lambda)
        w = module.weight
        del module._parameters["weight"]
        module.register_parameter("weight_bar", nn.Parameter(w.data))
        if estimator == "power":
            g = torch.Generator().manual_seed(u_seed)
            u = torch.randn(w.shape[0], generator=g)
            self.register_buffer("u", u / u.norm())
        self.last_sigma = None

    def _sigma(self, M):
        if self.estimator == "power":
            s, u = power_iteration(M, self.u, self.n_power_iter)
            self.u.copy_(u)
            return s
        return ESTIMATORS[self.estimator](M)

    def forward(self, *args):
        w = self.module.weight_bar
        with torch.no_grad():
            sigma = self._sigma(w.view(w.shape[0], -1).data)
        self.last_sigma = sigma
        sigma = torch.max(torch.ones_like(sigma), sigma / self.ln_lambda)
        setattr(self.module, "weight", w / sigma.expand_as(w))
        return self.module.forward(*args)
