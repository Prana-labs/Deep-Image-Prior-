"""Asynchronous per-iteration metric (FBC, blur, sharpness, ratio; SSIM every k steps) computation in a small CPU process pool.

The GPU loop hands each output frame (H,W,3 float32) to the pool and continues; results are
collected by step index. A bounded number of frames in flight (max_inflight) caps RAM use;
when the pool is behind, the training loop waits (it never drops frames).

mode="fast"     : dip.metrics.FastMetrics (validated against the originals, |diff| <= 1e-9)
mode="original" : the original functions from original_repo/code/utils/measure_utils.py
Each worker is single-threaded (OMP/MKL/OPENBLAS = 1) to keep CPU use predictable on the
shared machine.
"""
import collections
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor

_W = {}


def _init(mode, noisy_hwc, size, clean_chw=None):
    from . import metrics
    _W["mode"], _W["noisy"], _W["size"], _W["clean"] = mode, noisy_hwc, size, clean_chw
    if mode == "fast":
        _W["fast"] = metrics.FastMetrics(noisy_hwc, size)


def _work(step, frame_hwc, do_ssim=False):
    from . import metrics
    if _W["mode"] == "fast":
        fbc, b, s, r = _W["fast"](frame_hwc)
    else:
        fbc, b, s, r = metrics.original_metrics(frame_hwc, _W["noisy"], _W["size"])
    ss = metrics.ssim(_W["clean"], frame_hwc.transpose(2, 0, 1)) if do_ssim else float("nan")
    return step, fbc, b, s, r, ss


class Monitor:
    def __init__(self, noisy_hwc, mode="fast", workers=3, size=0.2, max_inflight=48, clean_chw=None):
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = "1"
        self.mode, self.max_inflight = mode, max_inflight
        if workers > 0:
            self.pool = ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                                            initializer=_init, initargs=(mode, noisy_hwc, size, clean_chw))
        else:
            self.pool = None
            _init(mode, noisy_hwc, size, clean_chw)
        self.pending = collections.deque()
        self.results = {}
        self.wait_s = 0.0

    def submit(self, step, frame_hwc, do_ssim=False):
        if self.pool is None:
            _, *res = _work(step, frame_hwc, do_ssim)
            self.results[step] = res
            return
        import time
        while len(self.pending) >= self.max_inflight:
            t0 = time.perf_counter()
            self._collect(self.pending.popleft())
            self.wait_s += time.perf_counter() - t0
        self.pending.append(self.pool.submit(_work, step, frame_hwc, do_ssim))

    def _collect(self, fut):
        step, *res = fut.result()
        self.results[step] = res

    def close(self):
        while self.pending:
            self._collect(self.pending.popleft())
        if self.pool is not None:
            self.pool.shutdown()
        return self.results
