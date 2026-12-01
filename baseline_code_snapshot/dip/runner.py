"""Training runner: one DIP denoising run -> one immutable run directory.

The loop replicates original denoising.py's closure + optimize(), step by step:
    zero_grad -> (input jitter) -> forward -> MSE(out, y0) -> backward
    -> PSNR(out, y0), PSNR(out, x) on the CPU copy of out (exactly as the original)
    -> backtracking check (original semantics, INCLUDING its quirk: after restoring the old
       weights the optimizer step is still applied with the gradients just computed, and the
       closure counter i is not advanced)
    -> optimizer.step()
Differences from the original that do not change the numbers: per-iteration metrics run
asynchronously in a CPU pool (dip.monitor); the backtracking snapshot is kept on the GPU
instead of being copied to the CPU; logs are CSV/JSON instead of a text file.

Usage:
  python -m dip.runner --config configs/B14.yaml --image image_F16_512rgb --seed 0 \
         --iters 2000 --out-root runs
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import subprocess
import sys
import time

sys.dont_write_bytecode = True
import numpy as np
import torch
import yaml

from . import data, metrics, models, stopping
from .monitor import Monitor
from .orig import project_root

LOG_COLS = ["step", "i", "loss", "psnr_gt", "psnr_noisy", "psnr_gt_ema", "ssim_gt",
            "fbc1", "fbc2", "fbc3", "fbc4", "fbc5", "blur", "sharp", "ratio", "fallback", "t_step"]


def cfg_hash(cfg):
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:8]


def git_head(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def environment(dev):
    import scipy, skimage
    e = dict(host=platform.node(), python=sys.version.split()[0], torch=torch.__version__,
             cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=np.__version__,
             scipy=scipy.__version__, skimage=skimage.__version__, device=str(dev),
             cudnn_deterministic=torch.backends.cudnn.deterministic,
             cudnn_benchmark=torch.backends.cudnn.benchmark,
             tf32_matmul=torch.backends.cuda.matmul.allow_tf32, tf32_cudnn=torch.backends.cudnn.allow_tf32,
             original_repo_head=git_head(os.path.join(project_root(), "original_repo")),
             ulyanov_repo_head=git_head(os.path.join(project_root(), "reference_repos", "deep-image-prior")),
             argv=sys.argv)
    if dev.type == "cuda":
        e["gpu"] = torch.cuda.get_device_name(0)
    return e


def save_png(chw, path):
    import imageio
    imageio.imwrite(path, (np.clip(chw.transpose(1, 2, 0), 0, 1) * 255.0).astype("uint8"))


def run(cfg, image, seed, iters, out_root, monitor_mode="fast", workers=3, device=None,
        deterministic=True, tf32=False, max_side=None, snapshots=None, ssim_every=10,
        dump_init=False, check_resources=True, tag=""):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    res_info = {}
    if check_resources and dev.type == "cuda":
        from . import resources
        ok, st = resources.check_gpu()
        res_info["gpu_before"] = st
        if not ok:
            raise SystemExit(f"GPU in use by another user, not starting: {st}")
        ok, st = resources.check_storage(os.path.dirname(os.path.abspath(out_root)), need_GiB=0.1)
        res_info["storage_before"] = st
        if not ok:
            raise SystemExit(f"storage guard refused: {st}")

    full_cfg = dict(cfg, image=image, iters=iters, max_side=max_side)
    h = cfg_hash(full_cfg)
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(out_root, f"{ts}_{cfg['name']}_{image}_s{seed}_{h}{('_' + tag) if tag else ''}")
    os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=False)
    json.dump(dict(full_cfg, seed=seed, cfg_hash=h, monitor=monitor_mode, workers=workers,
                   ssim_every=ssim_every), open(os.path.join(run_dir, "config.json"), "w"), indent=2)
    json.dump(dict(environment(dev), **res_info), open(os.path.join(run_dir, "env.json"), "w"), indent=2)

    data.seed_all(seed)
    img = data.load_clean(image)
    if max_side:
        img = np.ascontiguousarray(img[:, :max_side, :max_side])
    noisy = data.make_noisy(img, cfg["sigma_noise"])
    _, H, W = img.shape
    depth = cfg["input"]["depth"]
    z = data.make_input(cfg["input"], depth, H, W)
    net = models.build(cfg, depth)
    net, z = net.to(dev), z.to(dev)
    y = torch.from_numpy(noisy)[None].to(dev)
    noisy_hwc = np.ascontiguousarray(noisy.transpose(1, 2, 0))
    save_png(noisy, os.path.join(run_dir, "noisy.png"))
    save_png(img, os.path.join(run_dir, "clean.png"))
    if dump_init:
        np.save(os.path.join(run_dir, "init_noisy.npy"), noisy)
        np.save(os.path.join(run_dir, "init_z.npy"), z.cpu().numpy())

    mse = torch.nn.MSELoss()
    opt = torch.optim.Adam(net.parameters(), lr=cfg["lr"])
    reg = cfg.get("reg_noise_std", 0.0)
    z_saved, jitter = z.detach().clone(), z.detach().clone()
    ema_w = cfg.get("ema", 0.0)
    out_avg = None
    show_every = cfg.get("show_every", 100)
    backtracking = cfg.get("backtracking", True)
    snaps = set(snapshots if snapshots is not None else
                [0, 10, 50, 100, 200, 300, 500, 1000, 1500, 2000, 3000, 4000, 5000, 7500])
    snaps = {s for s in snaps if s < iters} | {iters - 1}

    mon = None if monitor_mode == "none" else Monitor(noisy_hwc, monitor_mode, workers, cfg.get("fbc_size", 0.2),
                                                     clean_chw=img)
    rows, last_net, psnr_noisy_last, i = [], None, 0.0, 0
    best = (-np.inf, None, -1)
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for step in range(iters):
        t0 = time.perf_counter()
        opt.zero_grad()
        zin = (z_saved + jitter.normal_() * reg) if reg > 0 else z
        out = net(zin)
        loss = mse(out, y)
        loss.backward()
        out_np = out.detach().cpu().numpy()[0]
        p_noisy, p_gt = metrics.psnr(noisy, out_np), metrics.psnr(img, out_np)
        p_ema = np.nan
        if ema_w > 0:
            out_avg = out.detach() if out_avg is None else out_avg * ema_w + out.detach() * (1 - ema_w)
            p_ema = metrics.psnr(img, out_avg.cpu().numpy()[0])
        if mon is not None:
            mon.submit(step, np.ascontiguousarray(out_np.transpose(1, 2, 0)),
                       do_ssim=(ssim_every > 0 and (step % ssim_every == 0 or step == iters - 1)))
        if step == 0 and dump_init:
            np.save(os.path.join(run_dir, "init_out0.npy"), out_np)
        if step in snaps:
            save_png(out_np, os.path.join(run_dir, "snapshots", f"iter_{step:05d}.png"))
        if p_gt > best[0]:
            best = (p_gt, out_np.copy(), step)

        fallback = False
        if backtracking and i % show_every:
            if p_noisy - psnr_noisy_last < -5:
                with torch.no_grad():
                    for new_p, p in zip(last_net, net.parameters()):
                        p.data.copy_(new_p)
                fallback = True
            else:
                last_net = [p.detach().clone() for p in net.parameters()]
                psnr_noisy_last = p_noisy
        opt.step()
        if dev.type == "cuda" and step == 9:
            torch.cuda.synchronize()
            peak_startup = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        rows.append([step, i, loss.item(), p_gt, p_noisy, p_ema, np.nan] + [np.nan] * 8 +
                    [int(fallback), time.perf_counter() - t0])
        if not fallback:
            i += 1
    t_loop = time.perf_counter() - t_start
    results = mon.close() if mon is not None else {}
    t_total = time.perf_counter() - t_start
    for r in rows:
        if r[0] in results:
            fbc, b, s, ratio, ss = results[r[0]]
            r[6] = ss
            r[7:12], r[12], r[13], r[14] = fbc, b, s, ratio

    log = np.array(rows, dtype=np.float64)
    np.savetxt(os.path.join(run_dir, "log.csv"), log, delimiter=",", header=",".join(LOG_COLS),
               comments="", fmt="%.17g")
    final = out_np
    np.save(os.path.join(run_dir, "final.npy"), final)
    save_png(final, os.path.join(run_dir, "final.png"))
    np.save(os.path.join(run_dir, "oracle_best.npy"), best[1])
    save_png(best[1], os.path.join(run_dir, "oracle_best.png"))

    summ = dict(run_dir=run_dir, config=cfg["name"], image=image, seed=seed, iters=iters,
                n_params=models.n_trainable(net), input_psnr=metrics.psnr(img, noisy),
                final_psnr=float(log[-1, 3]), final_ssim=float(log[-1, 6]),
                oracle_step=int(best[2]), oracle_psnr=float(best[0]),
                n_fallbacks=int(log[:, 15].sum()),
                s_per_iter_median=float(np.median(log[10:, 16])) if iters > 10 else float(np.median(log[:, 16])),
                loop_seconds=t_loop, total_seconds=t_total,
                monitor_wait_seconds=(mon.wait_s if mon else 0.0))
    if monitor_mode != "none" and iters > 0:
        st_step, st_i = stopping.stop_code(log[:, 1].astype(int), log[:, 14], num_iter=iters)
        summ["stop_code_eq8"] = dict(step=st_step, i=st_i,
                                     psnr=None if st_step is None else float(log[st_step, 3]))
        t = stopping.stop_paper(log[:, 14])
        summ["stop_paper_eq8"] = dict(t=t, psnr=None if t is None else float(log[t - 1, 3]))
    if dev.type == "cuda":
        summ["peak_gpu_mem_GiB_steady"] = torch.cuda.max_memory_allocated() / 2**30
        summ["peak_gpu_mem_GiB_startup"] = (peak_startup / 2**30) if iters > 9 else None
        summ["peak_gpu_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
    json.dump(summ, open(os.path.join(run_dir, "summary.json"), "w"), indent=2)
    open(os.path.join(run_dir, "DONE"), "w").write(dt.datetime.now().isoformat())
    return run_dir, summ


def load_cfg(path):
    with open(path) as f:
        return yaml.safe_load(f)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--image", default="image_F16_512rgb")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--out-root", required=True)
    p.add_argument("--monitor", default="fast", choices=["fast", "original", "none"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--nondeterministic", action="store_true", help="cudnn.benchmark=True as in the original script")
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--max-side", type=int, default=None, help="crop (tests only)")
    p.add_argument("--ssim-every", type=int, default=10)
    p.add_argument("--dump-init", action="store_true")
    p.add_argument("--no-resource-check", action="store_true")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    cfg = load_cfg(a.config)
    iters = a.iters or cfg["num_iter"]
    run_dir, summ = run(cfg, a.image, a.seed, iters, a.out_root, a.monitor, a.workers, a.device,
                        not a.nondeterministic, a.tf32, a.max_side, ssim_every=a.ssim_every,
                        dump_init=a.dump_init, check_resources=not a.no_resource_check, tag=a.tag)
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
