"""Run the full experiment matrix of the paper (portable driver for the submission).

Marmousi2 : 6 configs (A1, A2, B14, C, Dcode, Dpaper) x seeds 0, 1, 2 x 10,000 iterations, noise variant A
            -> Marmousi2_Research/runs/full_<id>/<timestamp>_<cfg>_marmousi2_A_s<seed>_<hash>_F_<cfg>_s<seed>/
Line 32   : Track A (controlled noise, variant "A") and Track B (field data, variant "field")
            x 6 configs x seeds 0, 1 x 5,000 iterations
            -> Line32_Research/runs/line32C1_trackA_full_<id>/..._F_trackA_<cfg>_s<seed>/  (and trackB)
Every run calls seismic_dip.seismic_runner with the same arguments as the original experiments
(checkpoint every 1,000 steps, spectral norms every 100, SSIM every 10, progress every 100).
Runs that already have a DONE file are skipped; an unfinished run resumes from its latest checkpoint.
Usage (from the repository root, with DIP_ROOT set):
    python scripts/run_experiments.py --dataset marmousi2 [--parallel 1] [--device cuda]
    python scripts/run_experiments.py --dataset line32    [--parallel 1]
    python scripts/run_experiments.py --dataset marmousi2 --configs A1 --seeds 0 --iters 300   # quick check
The ids default to those of the paper (20261128, 20261129) so that the analysis and paper scripts find the runs.
"""
import argparse
import glob
import os
import subprocess
import sys
import time

HERE = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CONFIGS = ["A1", "A2", "B14", "C", "Dcode", "Dpaper"]
ap = argparse.ArgumentParser()
ap.add_argument("--dataset", required=True, choices=["marmousi2", "line32"])
ap.add_argument("--id", default=None, help="experiment id (default: 20261128 for marmousi2, 20261129 for line32)")
ap.add_argument("--configs", default=",".join(CONFIGS))
ap.add_argument("--seeds", default=None, help="default: 0,1,2 (marmousi2) / 0,1 (line32)")
ap.add_argument("--iters", type=int, default=None, help="default: 10000 (marmousi2) / 5000 (line32)")
ap.add_argument("--tracks", default="A,field", help="line32 only: A (Track A), field (Track B)")
ap.add_argument("--parallel", type=int, default=1, help="runs at the same time on one GPU (the paper used 3)")
ap.add_argument("--device", default=None, help="cuda / cpu (default: cuda if available)")
ap.add_argument("--resource-check", action="store_true", help="enable the original GPU-occupancy guard (off by default)")
a = ap.parse_args()
assert os.environ.get("DIP_ROOT"), "set DIP_ROOT to <repo>/external (see scripts/setup_external.sh)"
m = a.dataset == "marmousi2"
rid = a.id or ("20261128" if m else "20261129")
seeds = [int(s) for s in (a.seeds or ("0,1,2" if m else "0,1")).split(",")]
iters = a.iters or (10000 if m else 5000)
configs = a.configs.split(",")
jobs = []
for t in (["A"] if m else a.tracks.split(",")):
    if m:
        out, proc, tag = os.path.join(HERE, "Marmousi2_Research", "runs", f"full_{rid}"), os.path.join(HERE, "Marmousi2_Research", "dataset", "processed"), "F_{c}_s{s}"
    else:
        trk = {"A": "trackA", "field": "trackB"}[t]
        out = os.path.join(HERE, "Line32_Research", "runs", f"line32C1_{trk}_full_{rid}")
        proc, tag = os.path.join(HERE, "Line32_Research", "dataset", "processed", "C1"), f"F_{trk}_{{c}}_s{{s}}"
    assert os.path.exists(os.path.join(proc, "preprocessing_record.json")), f"prepare the data first: {proc}"
    os.makedirs(out, exist_ok=True)
    for s in seeds:            # seed-major order, as in the paper
        for c in configs:
            jobs.append((t, c, s, out, proc, tag.format(c=c, s=s)))


def command(t, c, s, out, proc, tg):
    dirs = sorted(glob.glob(os.path.join(out, f"*_{tg}")))
    if any(os.path.exists(os.path.join(d, "DONE")) for d in dirs):
        return None
    cmd = [sys.executable, "-m", "seismic_dip.seismic_runner", "--config", os.path.join(HERE, "baseline_code_snapshot", "configs", f"{c}.yaml"),
           "--processed", proc, "--variant", t, "--seed", str(s), "--iters", str(iters), "--out-root", out,
           "--ckpt-every", "1000", "--sn-every", "100", "--gpu-every", "500", "--ssim-every", "10", "--progress-every", "100"]
    ck = sorted(glob.glob(os.path.join(dirs[-1], "checkpoints", "ckpt_step*.pt"))) if dirs else []
    if ck:
        cmd += ["--resume", ck[-1]]
    if a.device:
        cmd += ["--device", a.device]
    if not a.resource_check:
        cmd += ["--no-resource-check"]
    return cmd + ["--tag", tg]


def seal(out, tg):
    """Write SHA256SUMS over a finished run (all files except intermediate checkpoints), as done for the paper's runs.
    The line-32 analysis only reads sealed runs. Never overwrites an existing SHA256SUMS."""
    import hashlib
    for d in glob.glob(os.path.join(out, f"*_{tg}")):
        if not os.path.exists(os.path.join(d, "DONE")) or os.path.exists(os.path.join(d, "SHA256SUMS")):
            continue
        lines = []
        for root, _, files in os.walk(d):
            for f in files:
                if f.startswith("ckpt_step") or f.startswith("SHA256SUMS"):
                    continue
                p = os.path.join(root, f)
                h = hashlib.sha256(open(p, "rb").read()).hexdigest()
                lines.append(f"{h}  ./{os.path.relpath(p, d)}")
        open(os.path.join(d, "SHA256SUMS"), "w").write("\n".join(sorted(lines, key=lambda l: l.split("  ", 1)[1])) + "\n")


env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "1"))
active, todo, failed = [], list(jobs), []
print(f"{len(jobs)} runs, {iters} iterations each, parallel={a.parallel}")
while todo or active:
    for p_, j in list(active):
        if p_.poll() is not None:
            active.remove((p_, j))
            print(f"[{time.strftime('%H:%M:%S')}] finished {j[5]} (exit {p_.returncode})", flush=True)
            if p_.returncode:
                failed.append(j[5])
            else:
                seal(j[3], j[5])
    while todo and len(active) < a.parallel:
        j = todo.pop(0)
        cmd = command(*j)
        if cmd is None:
            seal(j[3], j[5])
            print(f"skip (done) {j[5]}")
            continue
        log = open(os.path.join(j[3], f"{j[5]}.stdout"), "a")
        active.append((subprocess.Popen(cmd, cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT), j))
        print(f"[{time.strftime('%H:%M:%S')}] start {j[5]}", flush=True)
    time.sleep(5)
print("failed runs:", failed or "none")
sys.exit(1 if failed else 0)
