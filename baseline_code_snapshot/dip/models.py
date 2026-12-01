"""Network construction for all configurations.

A1 / B / C / D-code   -> the ORIGINAL `decoder` class from original_repo (unchanged objects).
A2                    -> the ORIGINAL Ulyanov `skip` network from reference_repos.
D-paper and H-tests   -> the original `decoder` built without Lipschitz control, then
                         (i) its Gaussian kernels rewritten for a chosen sigma list and
                         (ii) every 3×3 conv wrapped in SpectralNormEst with a chosen estimator.
                         This keeps the module order and the RNG consumption of the original
                         constructor, so with sigmas = code list and estimator = "svd" the
                         result is identical to decoder(ln_lambda=λ, upsample_mode='gaussian')
                         (verified in tests/test_models.py).
"""
import numpy as np
import torch
import torch.nn as nn

from .orig import shi_common, shi_models, uly_models
from .spectral import SpectralNormEst

CODE_SIGMAS = [0.1, 0.1, 0.1, 0.5, 0.5]


def build_original_decoder(depth, ln_lambda, upsample):
    return shi_models().decoder(num_input_channels=depth, num_output_channels=3, ln_lambda=ln_lambda,
                                upsample_mode=upsample, pad="reflection", need_sigmoid=True, need_bias=True)


def build_ulyanov_skip(depth):
    return uly_models().get_net(depth, "skip", "reflection", skip_n33d=128, skip_n33u=128, skip_n11=4,
                                num_scales=5, upsample_mode="bilinear")


def build_wrapped_decoder(depth, ln_lambda, upsample, sigmas=None, estimator="svd", n_power_iter=1):
    """Original decoder (λ off) + our SpectralNormEst on the 3×3 convs + optional sigma list."""
    common = shi_common()
    net = build_original_decoder(depth, 0, upsample)
    ups = [m for m in net.modules() if isinstance(m, common.gaussian)]
    if upsample == "gaussian" and sigmas is not None:
        assert len(sigmas) == len(ups) == 5
        for m, s in zip(ups, sigmas):
            k = torch.from_numpy(common.get_kernel(kernel_width=5, sigma=s))
            for i in range(m.n_planes):
                m.upsampler_.weight.data[i, 0] = k
            m.kernel, m.sigma = k.numpy(), s
    if ln_lambda > 0:
        k = 0
        for seq in [m for m in net.modules() if isinstance(m, nn.Sequential)]:
            for j, child in enumerate(seq):
                if isinstance(child, nn.Conv2d) and child.kernel_size == (3, 3):
                    seq[j] = SpectralNormEst(child, ln_lambda, estimator, n_power_iter, u_seed=k)
                    k += 1
        assert k == 12, k
    return net


def build(cfg, depth=32):
    """cfg: dict from a configs/*.yaml file."""
    arch = cfg["arch"]
    if arch == "decoder":
        return build_original_decoder(depth, cfg["ln_lambda"], cfg["upsample"])
    if arch == "skip":
        return build_ulyanov_skip(depth)
    if arch == "decoder_wrapped":
        return build_wrapped_decoder(depth, cfg["ln_lambda"], cfg["upsample"], cfg.get("sigmas"),
                                     cfg.get("sn_estimator", "svd"), cfg.get("n_power_iter", 1))
    raise ValueError(arch)


def lipschitz_layers(net):
    """(name, module) of every Lipschitz-normalised conv, original or ours."""
    sn_orig = shi_common().SpectralNorm
    return [(n, m) for n, m in net.named_modules() if isinstance(m, (sn_orig, SpectralNormEst))]


def n_trainable(net):
    return sum(p.numel() for p in net.parameters() if p.requires_grad)
