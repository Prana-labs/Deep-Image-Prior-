"""Per-iteration metrics: fast re-implementations of the original functions + PSNR/SSIM.

Every fast function reproduces `original_repo/code/utils/measure_utils.py` operation by
operation (same dtypes: float32 grayscale, float64 FFT/maps). They differ only where the
original does redundant work:

* FBC  (get_circular_statastic): the FFT of the reference image (the noisy y0, fixed during a
  run) and the ring masks are computed once instead of every iteration; band means use index
  gathers instead of multiplying full-size masks.  Only summation order differs (~1e-16).
* Crete blur (PerceptualBlurMetric): the box filters use the original convolve2d call; the four
  [1,-1] difference convolutions are replaced by array slices (bit-exact).
* MLV sharpness (MLVSharpnessMeasure): the 8-neighbour map is built with one padded array
  instead of nine zero-filled copies (bit-identical values); the full Python sort of all
  pixels is replaced by `np.partition` of the top T+1 values, which are the only ones used.

Equivalence to the original (|diff| <= 1e-9) is checked by tests/test_metrics.py and, on
>= 1000 real training frames, by scripts/validate_metrics.py.
"""
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity


def rgb2gray(rgb):
    """Identical expression to original common_utils.rgb2gray (float32 in -> float32 out)."""
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = 0.2989 * r + 0.5870 * g + 0.1140 * b
    return np.clip(gray, 0, 1)


def _gray(img):
    return rgb2gray(img) if img.ndim == 3 else img


class FBC:
    """Frequency-band correspondence H̄_k(t) = mean_{bins in band k} clip(|F f(t)| / |F y0|, 0, 1).

    Band layout copied from the original: radii (W/2)·linspace(size, 1, int(1/size)) around
    (int(W/2), int(H/2)); bins outside the largest disc (the corners) are not used.
    """

    def __init__(self, ref_hwc, size=0.2):
        assert 0 < size < 1
        g = _gray(ref_hwc)
        ft = abs(np.fft.fftshift(np.fft.fft2(g)))
        self.denom = ft + 1e-8
        h, w = self.denom.shape
        self.shape = (h, w)
        center = (int(w / 2), int(h / 2))
        Y, X = np.ogrid[:h, :w]
        dist = np.sqrt((X - center[0]) ** 2 + (Y - center[1]) ** 2)
        self.band_idx, self.band_cnt, self.radii = [], [], []
        pre = np.zeros((h, w))
        for sz in np.linspace(size, 1, int(1 / size)):
            radius = center[0] * sz
            mask = (dist <= radius).astype(np.int32)
            ring = (mask - pre).astype(np.int32)
            pre = mask
            assert ring.min() >= 0
            self.band_idx.append(np.flatnonzero(ring))
            self.band_cnt.append(int(ring.sum()))
            self.radii.append(radius)

    def __call__(self, img_hwc):
        g = _gray(img_hwc)
        ft = abs(np.fft.fftshift(np.fft.fft2(g)))
        m = np.clip(ft / self.denom, 0, 1).ravel().astype(np.float64)
        return [float(np.sum(m[idx]) / cnt) for idx, cnt in zip(self.band_idx, self.band_cnt)]


def crete_blur(img, filt_size=9):
    """Same value as original PerceptualBlurMetric(img, FiltSize=9).

    The two box filters use the ORIGINAL scipy convolve2d call (a slice-sum version differed by
    up to 1.4e-11 through summation order, which the ratio amplifies when sharpness ~ 1e-7; see
    the Phase 0b report). The four [1,-1] difference filters are replaced by array slices, which
    is bit-exact: a single float64 subtraction of float32 values.
    """
    from scipy.signal import convolve2d as conv2
    I = _gray(img)
    m, n = I.shape
    Hv = 1.0 / filt_size * np.ones((1, filt_size))
    Bver = conv2(I, Hv, "same")
    Bhor = conv2(I, Hv.T, "same")
    s, e = int(np.ceil(filt_size / 2)), int(np.floor(filt_size / 2))
    bver, bhor = Bver[s:m - e, s:n - e], Bhor[s:m - e, s:n - e]
    Ic = I[s:m - e, s:n - e].astype(np.float64)

    def dx(a):
        return np.abs(a[1:-1, 1:-1] - a[1:-1, 0:-2])

    def dy(a):
        return np.abs(a[1:-1, 1:-1] - a[0:-2, 1:-1])

    D_Fver, D_Fhor = dx(Ic), dy(Ic)
    D_Bver, D_Bhor = dx(bver), dy(bhor)
    D_Vver = D_Fver - D_Bver
    D_Vver[D_Vver < 0] = 0
    D_Vhor = D_Fhor - D_Bhor
    D_Vhor[D_Vhor < 0] = 0
    s_Fver, s_Fhor = np.sum(D_Fver), np.sum(D_Fhor)
    s_Vver, s_Vhor = np.sum(D_Vver), np.sum(D_Vhor)
    b_Fver = (s_Fver - s_Vver) / s_Fver
    b_Fhor = (s_Fhor - s_Vhor) / s_Fhor
    return max(b_Fver, b_Fhor)


def mlv_map(im):
    """Bit-identical to original MLVMap: max over 8 neighbours of (x_k - x_5), with the same
    zero borders the original's shifted zero arrays create."""
    x = _gray(im)
    xs, ys = x.shape
    Z = np.zeros((xs + 1, ys + 1))
    Z[2:xs - 1, 2:ys - 1] = x[2:xs - 1, 2:ys - 1]
    c = Z[2:xs - 1, 2:ys - 1]

    def sh(di, dj):
        return Z[2 + di:xs - 1 + di, 2 + dj:ys - 1 + dj]

    offs = [(1, 1), (1, 0), (1, -1), (0, 1), (0, -1), (-1, 1), (-1, 0), (-1, -1)]
    dd = sh(*offs[0]) - c
    for o in offs[1:]:
        dd = np.maximum(dd, sh(*o) - c)
    return dd


def mlv_sharpness(im, T=1000, alpha=-0.01):
    """Same value as original MLVSharpnessMeasure(im): uses sorted values at ranks 2..T
    (0-based, descending), weighted by exp(alpha·rank)."""
    vec = mlv_map(im).ravel()
    N = vec.size
    k = min(N, T + 1)
    top = np.sort(np.partition(vec, N - k)[N - k:])[::-1]
    w = top[1:] * np.exp(np.dot(alpha, range(1, k)))
    w = w[1:T]
    return np.sqrt(np.mean(np.power(w, 2)))


def blur_sharp_ratio(img):
    b, s = crete_blur(img), mlv_sharpness(img)
    return b, s, b / s


def psnr(ref_chw, out_chw):
    """skimage PSNR with data_range=1 (equals the old `compare_psnr` for images in [0,1])."""
    return float(peak_signal_noise_ratio(ref_chw, out_chw, data_range=1.0))


def ssim(ref_chw, out_chw):
    """skimage SSIM, 7×7 uniform window, data_range=1, channels on axis 0 (evaluation only)."""
    return float(structural_similarity(ref_chw, out_chw, channel_axis=0, data_range=1.0))


def original_metrics(out_hwc, noisy_hwc, size=0.2):
    """The original functions, called exactly as in denoising.py's closure."""
    from .orig import shi_utils
    mu = shi_utils("measure_utils")
    fbc = mu.get_circular_statastic(out_hwc, noisy_hwc, size=size)
    b = mu.PerceptualBlurMetric(out_hwc)
    s = mu.MLVSharpnessMeasure(out_hwc)
    return [float(v) for v in fbc], float(b), float(s), float(b / s)


class FastMetrics:
    def __init__(self, noisy_hwc, size=0.2):
        self.fbc = FBC(noisy_hwc, size)

    def __call__(self, out_hwc):
        b, s, r = blur_sharp_ratio(out_hwc)
        return self.fbc(out_hwc), float(b), float(s), float(r)
