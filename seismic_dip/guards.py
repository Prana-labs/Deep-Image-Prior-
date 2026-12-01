"""Resource guards for the shared workstation (no scheduler).

GPU guard : proceed ONLY if mean GPU utilisation over `samples`
readings is below max_util_pct (20 %) AND at least min_free_GiB (8 GiB) of GPU memory is free.
(The baseline guard refused whenever other users held > 2 GiB, which an idle foreign process
holding 3.9 GiB triggers permanently.) The guard only reads nvidia-smi; it never touches other
users' processes.
Override : environment variable
SEISMIC_GPU_MAX_UTIL raises the utilisation limit (e.g. 101 = ignore load, i.e. share the GPU); the 8 GiB free-memory
requirement always stays. Without the variable the approved default of 20 % applies.
SSD guard: refuses any write that would leave less than `keep_free_GiB` free on the target filesystem.
"""
import getpass
import shutil
import time

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "baseline_code_snapshot"))
from dip import resources  # unchanged baseline helpers


def check_gpu(max_util_pct=None, min_free_GiB=8.0, samples=5, interval_s=1.0, status_fn=None):
    if max_util_pct is None:
        max_util_pct = float(os.environ.get("SEISMIC_GPU_MAX_UTIL", 20.0))
    status_fn = status_fn or resources.gpu_status
    readings = []
    for k in range(samples):
        readings.append(status_fn())
        if k < samples - 1:
            time.sleep(interval_s)
    me = getpass.getuser()
    last = readings[-1]
    foreign = [a for a in last["apps"] if a["user"] != me and a["mem_MiB"] > 64]
    util = sum(r["util"] for r in readings) / len(readings)
    free_GiB = (last["total_MiB"] - last["used_MiB"]) / 1024
    reasons = []
    if util >= max_util_pct:
        reasons.append(f"GPU busy: mean util {util:.0f} % >= {max_util_pct} %")
    if free_GiB < min_free_GiB:
        reasons.append(f"free GPU memory {free_GiB:.1f} GiB < {min_free_GiB} GiB")
    return not reasons, dict(mean_util_pct=util, free_GiB=free_GiB, foreign=foreign, reasons=reasons,
                             max_util_pct=max_util_pct,
                             readings=readings)


def check_ssd(path, need_bytes, keep_free_GiB=2.0):
    free = shutil.disk_usage(path).free
    after = (free - need_bytes) / 2**30
    ok = after >= keep_free_GiB
    return ok, dict(path=path, free_GiB=free / 2**30, need_MiB=need_bytes / 2**20, free_after_GiB=after,
                    keep_free_GiB=keep_free_GiB)
