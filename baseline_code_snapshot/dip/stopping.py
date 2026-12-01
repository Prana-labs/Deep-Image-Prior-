"""Stopping rules, evaluated OFFLINE on the per-step log (never uses the clean image except
`oracle`, which is an evaluation reference only).

Eq. 8 (paper):  Δr(t) = | mean r(t-1..t-n) - mean r(t-n-1..t-2n) | ;  stop at first t with Δr<ε
Code (denoising.py L109-118), replicated exactly, including its quirks:
  * ratio_list is indexed by the closure counter i, which does NOT advance on a backtracking
    fall-back step; the check runs on every step (including fall-back steps);
  * condition i > 2n; old window ratio_list[i-2n : i-n] (n values);
    recent window ratio_list[i-n+1 : i] (n-1 = 99 values, excludes i-n and i).
"""
import numpy as np


def stop_code(i_counter, ratios, n=100, eps=0.01, num_iter=None):
    """Replays the original closure. Returns (step_index, i) of the stop, or (None, None)."""
    L = num_iter or (max(i_counter) + 1)
    rl = np.zeros(L)
    for step, (i, r) in enumerate(zip(i_counter, ratios)):
        rl[i] = r
        if i > n * 2:
            r1 = np.mean(rl[i - n * 2:i - n])
            r2 = np.mean(rl[i - n + 1:i])
            if np.abs(r1 - r2) < eps:
                return step, int(i)
    return None, None


def stop_paper(ratios, n=100, eps=0.01):
    """Eq. 8 as written in the paper, on the per-iteration ratio sequence r(0..T-1).
    Returns the first t with Δr(t) < ε (t >= 2n), else None."""
    r = np.asarray(ratios, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(r)])
    for t in range(2 * n, len(r) + 1):
        recent = (c[t] - c[t - n]) / n
        old = (c[t - n] - c[t - 2 * n]) / n
        if abs(recent - old) < eps:
            return t
    return None


def delta_r_paper(ratios, n=100):
    r = np.asarray(ratios, dtype=np.float64)
    c = np.concatenate([[0.0], np.cumsum(r)])
    out = np.full(len(r) + 1, np.nan)
    t = np.arange(2 * n, len(r) + 1)
    out[t] = np.abs((c[t] - c[t - n]) / n - (c[t - n] - c[t - 2 * n]) / n)
    return out


def oracle(psnr_gt):
    """Index of max PSNR w.r.t. the clean image (evaluation reference only)."""
    k = int(np.nanargmax(psnr_gt))
    return k, float(psnr_gt[k])
