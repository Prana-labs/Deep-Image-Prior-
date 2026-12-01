"""Data generation (RNG order), stopping rules, asynchronous monitor."""
import numpy as np
import torch

from dip import data, models, stopping
from dip.monitor import Monitor
from dip.orig import shi_models, shi_utils


def test_rng_order_matches_original_script():
    """Literal transcription of the (seeded) original denoising.py set-up vs our functions."""
    cu = shi_utils("common_utils")
    np.random.seed(0); torch.manual_seed(0)
    img_pil = cu.crop_image(cu.get_image(data.image_path("image_F16_512rgb"), -1)[0], d=32)
    img_np = cu.pil_to_np(img_pil)
    _, noisy0 = cu.get_noisy_image(img_np, 25 / 255.)
    z0 = cu.get_noise(32, "fourier", (img_pil.size[1] // 32, img_pil.size[0] // 32), var=1)
    net0 = shi_models().decoder(num_input_channels=32, num_output_channels=3, ln_lambda=1.4,
                                upsample_mode="bilinear", pad="reflection", need_sigmoid=True, need_bias=True)
    data.seed_all(0)
    img = data.load_clean("image_F16_512rgb")
    noisy = data.make_noisy(img, 25)
    z = data.make_input(dict(method="fourier", var=1.0, scale=32), 32, *img.shape[1:])
    net = models.build(dict(arch="decoder", ln_lambda=1.4, upsample="bilinear"))
    assert np.array_equal(img, img_np) and np.array_equal(noisy, noisy0) and torch.equal(z, z0)
    assert all(torch.equal(a, b) for a, b in zip(net0.parameters(), net.parameters()))


def test_noise_level():
    img = data.load_clean("image_F16_512rgb")
    np.random.seed(0)
    y = data.make_noisy(img, 25)
    d = (y - img)[(y > 0) & (y < 1)]
    assert abs(d.std() * 255 - 25) < 1.5


def _original_closure_stop(i_seq, r_seq, n=100, eps=0.01, num_iter=3000):
    """Literal copy of denoising.py L109-118 logic."""
    ratio_list = np.zeros(num_iter)
    for step, (i, ratio_it) in enumerate(zip(i_seq, r_seq)):
        ratio_list[i] = ratio_it
        if i > n * 2:
            ratio1 = np.mean(ratio_list[i - n * 2:i - n])
            ratio2 = np.mean(ratio_list[i - n + 1:i])
            if np.abs(ratio1 - ratio2) < eps:
                return step
    return None


def test_stop_code_replicates_original():
    rng = np.random.default_rng(0)
    for trial in range(20):
        T = 3000
        r = 0.5 + 0.3 * np.exp(-np.arange(T) / rng.uniform(100, 1000)) + 0.003 * rng.standard_normal(T)
        i_seq, i = [], 0
        for step in range(T):
            i_seq.append(i)
            if rng.random() > 0.01:
                i += 1
        eps = rng.choice([0.001, 0.005, 0.01, 0.05])
        assert stopping.stop_code(i_seq, r, eps=eps, num_iter=T)[0] == _original_closure_stop(i_seq, r, eps=eps)


def test_stop_paper_bruteforce():
    rng = np.random.default_rng(1)
    r = 0.5 + 0.2 * np.exp(-np.arange(2000) / 300) + 0.002 * rng.standard_normal(2000)
    n, eps = 100, 0.01
    bf = next((t for t in range(2 * n, 2001)
               if abs(r[t - n:t].mean() - r[t - 2 * n:t - n].mean()) < eps), None)
    assert stopping.stop_paper(r, n, eps) == bf


def test_monitor_pool_equals_sync(images):
    frames = [images[k][0] for k in ["image_F16_512rgb_clean", "image_F16_512rgb_noisy", "uniform_random"]]
    ref = images["image_F16_512rgb_noisy"][1]
    clean = images["image_F16_512rgb_clean"][0].transpose(2, 0, 1)
    sync, pool = Monitor(ref, "fast", workers=0, clean_chw=clean), Monitor(ref, "fast", workers=2, clean_chw=clean)
    for k, f in enumerate(frames):
        sync.submit(k, f, do_ssim=True); pool.submit(k, f, do_ssim=True)
    a, b = sync.close(), pool.close()
    assert sorted(a) == sorted(b) == [0, 1, 2]
    for k in a:
        assert np.allclose(np.array(a[k][0]), np.array(b[k][0]), atol=0, rtol=0) and a[k][1:] == b[k][1:]
