"""Fast metrics vs the ORIGINAL functions (original_repo/code/utils/measure_utils.py)."""
import numpy as np
import pytest

from dip import metrics
from dip.orig import shi_utils

TOL = 1e-9
CASES = ["image_F16_512rgb_clean", "image_F16_512rgb_noisy", "image_House256rgb_clean",
         "image_House256rgb_noisy", "kodim01_clean", "kodim01_noisy",
         "uniform_random", "near_constant", "smooth_ramp"]


@pytest.fixture(scope="module")
def mu():
    return shi_utils("measure_utils")


@pytest.mark.parametrize("case", CASES)
def test_fbc(images, mu, case):
    img, ref = images[case]
    a = np.array(mu.get_circular_statastic(img, ref, size=0.2))
    b = np.array(metrics.FBC(ref, 0.2)(img))
    print(case, "FBC max|diff| =", np.abs(a - b).max())
    assert a.shape == b.shape == (5,)
    assert np.abs(a - b).max() <= TOL


@pytest.mark.parametrize("case", [c for c in CASES if c != "smooth_ramp"])
def test_crete_blur(images, mu, case):
    img, _ = images[case]
    a, b = mu.PerceptualBlurMetric(img), metrics.crete_blur(img)
    print(case, "blur", a, "max|diff| =", abs(a - b))
    assert a == b


def test_crete_blur_degenerate(images, mu):
    """Ramp along one axis: s_F = 0 on the other axis -> both return the same (nan-propagating) max."""
    img, _ = images["smooth_ramp"]
    with np.errstate(all="ignore"):
        a, b = mu.PerceptualBlurMetric(img), metrics.crete_blur(img)
    assert (np.isnan(a) and np.isnan(b)) or abs(a - b) <= TOL


@pytest.mark.parametrize("case", CASES)
def test_mlv_map_bitwise(images, mu, case):
    img, _ = images[case]
    assert np.array_equal(mu.MLVMap(img), metrics.mlv_map(img))


@pytest.mark.parametrize("case", CASES)
def test_mlv_sharpness(images, mu, case):
    img, _ = images[case]
    a, b = mu.MLVSharpnessMeasure(img), metrics.mlv_sharpness(img)
    print(case, "MLV", a, "diff", abs(a - b))
    assert abs(a - b) <= TOL


def test_rgb2gray_identical(images):
    cu = shi_utils("common_utils")
    img, _ = images["kodim01_clean"]
    g0, g1 = cu.rgb2gray(img), metrics.rgb2gray(img)
    assert g0.dtype == g1.dtype == np.float32 and np.array_equal(g0, g1)


def test_fbc_band_layout():
    f = metrics.FBC(np.zeros((512, 512, 3), np.float32) + 0.5)
    assert f.band_cnt == [8245, 24692, 41204, 57612, 74106]
    assert abs(1 - sum(f.band_cnt) / 512**2 - 0.215) < 0.001


def test_psnr_matches_definition(images):
    x, y = images["image_F16_512rgb_clean"]
    mse = np.mean((x.astype(np.float64) - y.astype(np.float64)) ** 2)
    assert abs(metrics.psnr(x, y) - 10 * np.log10(1 / mse)) < 1e-4
