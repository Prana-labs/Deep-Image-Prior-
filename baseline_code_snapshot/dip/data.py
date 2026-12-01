"""Image loading, noise and network input, using the ORIGINAL helper functions.

The call order seed -> noisy image (NumPy RNG) -> input z (torch CPU RNG) -> network init
(torch CPU RNG) is the order of original denoising.py, so with the same seed our pipeline
creates exactly the same y0, z and initial weights as the (seeded) original script.
"""
import os

import numpy as np
import torch

from .orig import project_root, shi_utils, uly_utils

IMAGES = ["image_Baboon512rgb", "image_F16_512rgb", "image_House256rgb", "image_Lena512rgb",
          "image_Peppers512rgb", "kodim01", "kodim02", "kodim03", "kodim12"]


def image_path(name):
    return os.path.join(project_root(), "original_repo", "dataset", "denoising", name + ".png")


def load_clean(name, d=32):
    cu = shi_utils("common_utils")
    img_pil = cu.crop_image(cu.get_image(image_path(name), -1)[0], d=d)
    return cu.pil_to_np(img_pil)


def seed_all(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)


def make_noisy(img_np, sigma255):
    """Original get_noisy_image (global NumPy RNG): clip(x + N(0, σ/255), 0, 1) as float32."""
    return shi_utils("common_utils").get_noisy_image(img_np, sigma255 / 255.)[1]


def make_input(spec, depth, H, W):
    """spec: {method: fourier|noise, var, scale, source: shi|uly}. scale=32 -> (H/32, W/32)."""
    s = spec.get("scale", 32)
    cu = uly_utils("common_utils") if spec.get("source", "shi") == "uly" else shi_utils("common_utils")
    return cu.get_noise(depth, spec["method"], (H // s, W // s), var=spec["var"]).detach()
