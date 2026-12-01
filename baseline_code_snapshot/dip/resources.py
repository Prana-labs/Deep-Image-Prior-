"""Resource checks before a run: GPU occupancy by others, RAM and our /dev/shm usage."""
import getpass
import os
import shutil
import subprocess


def gpu_status():
    q = lambda args: subprocess.run(["nvidia-smi"] + args + ["--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=30).stdout.strip()
    util, used, total = [float(x) for x in q(["--query-gpu=utilization.gpu,memory.used,memory.total"]).split(",")]
    apps = []
    for line in q(["--query-compute-apps=pid,used_memory"]).splitlines():
        if not line.strip():
            continue
        pid, mem = [x.strip() for x in line.split(",")]
        try:
            user = subprocess.run(["ps", "-o", "user=", "-p", pid], capture_output=True, text=True).stdout.strip()
        except Exception:
            user = "?"
        apps.append(dict(pid=int(pid), mem_MiB=float(mem), user=user))
    return dict(util=util, used_MiB=used, total_MiB=total, apps=apps)


def check_gpu(max_foreign_util=20, max_foreign_mem_MiB=2048):
    """Refuse to start if another user's job is visibly using the GPU."""
    st = gpu_status()
    me = getpass.getuser()
    foreign = [a for a in st["apps"] if a["user"] != me and a["mem_MiB"] > 64]
    foreign_mem = sum(a["mem_MiB"] for a in foreign)
    ok = not (foreign_mem > max_foreign_mem_MiB or (foreign and st["util"] > max_foreign_util))
    return ok, st


def mem_available_GiB():
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2**20
    return float("nan")


def dir_size_GiB(path):
    out = subprocess.run(["du", "-sk", path], capture_output=True, text=True).stdout.split()
    return int(out[0]) / 2**20 if out else 0.0


def check_storage(project_root_shm, need_GiB=1.0, cap_GiB=32.0, min_avail_GiB=64.0):
    """Same policy as scripts/storage_guard.sh: cap = min(cap, 10 % MemAvailable)."""
    avail = mem_available_GiB()
    used = dir_size_GiB(project_root_shm) if os.path.exists(project_root_shm) else 0.0
    cap = min(cap_GiB, 0.1 * avail)
    free_fs = shutil.disk_usage(project_root_shm).free / 2**30 if os.path.exists(project_root_shm) else float("nan")
    ok = avail >= min_avail_GiB and used + need_GiB <= cap and free_fs > 4 * need_GiB
    return ok, dict(mem_available_GiB=avail, used_GiB=used, cap_GiB=cap, fs_free_GiB=free_fs, need_GiB=need_GiB)
