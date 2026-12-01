"""Seismic DIP runner: baseline dip/runner.py loop + checkpoint/resume + extra logging.

TRAINING MATHS IS UNCHANGED. The per-step sequence is copied from baseline_code_snapshot/dip/runner.py
(zero_grad -> optional jitter -> forward -> MSE(out, y0) -> backward -> PSNRs -> backtracking with the
original quirk -> optimizer.step) and uses the same baseline modules (data.seed_all, data.make_input,
models.build, metrics, Monitor, stopping). tests/test_seismic_runner.py checks on the CPU that with
the same inputs this loop gives bit-identical logs to the baseline runner, and that an interrupted
+ resumed run is bit-identical to an uninterrupted one.

Differences from the baseline runner (all outside the training maths):
  * data: prepared Marmousi2 clean/noisy arrays (SHA-256 verified); noise is NOT re-drawn per run, so
    every configuration and seed sees the same noise realisation; the NumPy RNG is not consumed by noise;
  * checkpoints every `ckpt_every` steps (atomic write) and `--resume <checkpoint>`;
  * spectral norms of every 3x3 conv every `sn_every` steps (spectral_norms.csv);
  * nvidia-smi samples every `gpu_every` steps (gpu_log.csv);
  * summary adds the flat-grey and noisy-input baselines, NaN counts and both stopping rules.

Usage (from seismic_DIP/):
  DIP_ROOT=<folder with original_repo/ and reference_repos/> python -m seismic_dip.seismic_runner \
     --config configs/Dpaper.yaml --processed Marmousi2_Research/dataset/processed --seed 0 \
     --iters 300 --out-root runs
"""
import argparse
import datetime as dt
import json
import os
import sys
import time

sys.dont_write_bytecode = True
from . import data_line32, data_seismic, guards  # noqa: E402  (also puts the baseline snapshot on sys.path)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import yaml  # noqa: E402

from dip import data, metrics, models, stopping  # noqa: E402  (unchanged baseline)
from dip.monitor import Monitor  # noqa: E402
from dip.runner import LOG_COLS, cfg_hash, environment, save_png  # noqa: E402

CKPT_VERSION = 1


def conv3x3_layers(net):
    """(name, weight tensor, lambda or None, module) for every 3x3 conv, wrapped or not."""
    from dip.orig import shi_common
    from dip.spectral import SpectralNormEst
    sn_orig = shi_common().SpectralNorm
    out, wrapped_ids = [], set()
    for name, m in net.named_modules():
        if isinstance(m, (sn_orig, SpectralNormEst)):
            w = m.module.weight_bar
            lam = float(m.ln_lambda) if isinstance(m, SpectralNormEst) else float(m.ln_lambda)
            out.append((name, w, lam, m))
            wrapped_ids.add(id(m.module))
    for name, m in net.named_modules():
        if isinstance(m, nn.Conv2d) and m.kernel_size == (3, 3) and id(m) not in wrapped_ids:
            out.append((name, m.weight, None, m))
    return out


def gaussian_settings(net):
    from dip.orig import shi_common
    g = shi_common().gaussian
    out = []
    for n, m in net.named_modules():
        if isinstance(m, g):
            k = np.asarray(m.kernel, dtype=np.float64)
            out.append(dict(layer=n, sigma=getattr(m, "sigma", None), kernel_width=int(k.shape[0]),
                            kernel_sum=float(k.sum()), kernel_centre=float(k[k.shape[0] // 2, k.shape[1] // 2]),
                            kernel=k.tolist()))
    return out


def spectral_row(step, layers):
    row = [step]
    for _, w, lam, m in layers:
        W = w.detach().double().cpu().reshape(w.shape[0], -1)
        s = float(torch.linalg.svdvals(W)[0])
        est = getattr(m, "last_sigma", None)
        est = float(est) if est is not None else np.nan
        # norm of the weight the network actually uses: w / max(1, sigma_used / lambda), where
        # sigma_used is the estimator's value (power iteration) or the exact SVD value (original code)
        used = est if np.isfinite(est) else s
        eff = s / max(1.0, used / lam) if lam else s
        row += [s, eff, est]
    return row


def _rng_state():
    st = dict(torch=torch.get_rng_state(), numpy=np.random.get_state())
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng_state(st):
    torch.set_rng_state(st["torch"])
    np.random.set_state(st["numpy"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def _drain(mon):
    if mon is None or mon.pool is None:
        return
    while mon.pending:
        mon._collect(mon.pending.popleft())


def run(cfg, processed, seed, iters, out_root, variant="A", monitor_mode="fast", workers=3, device=None,
        deterministic=True, tf32=False, crop=None, snapshots=None, ssim_every=10, ckpt_every=0,
        sn_every=100, gpu_every=500, check_resources=True, tag="", resume=None, stop_after=None,
        progress_every=100):
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32

    # 2026-11-29 (Part B): line-32 crops use data_line32; Marmousi2 inputs take the unchanged data_seismic path.
    loader = data_line32 if data_line32.is_line32(processed) else data_seismic
    clean, noisy, dinfo = loader.load(processed, variant, crop)
    image = dinfo.get("image_tag", f"marmousi2_{variant}") + (f"_crop{crop}" if crop else "")

    res_info = {}
    if check_resources and dev.type == "cuda":
        from dip import resources
        ok, st = guards.check_gpu()
        res_info["gpu_guard"] = {k: v for k, v in st.items() if k != "readings"}
        if not ok:
            raise SystemExit(f"GPU guard refused: {st['reasons']}")
        ok, st = resources.check_storage(os.path.dirname(os.path.abspath(out_root)), need_GiB=0.5)
        res_info["shm_guard"] = st
        if not ok:
            raise SystemExit(f"/dev/shm guard refused: {st}")

    if resume:
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        assert ck["version"] == CKPT_VERSION
        run_dir = ck["run_dir"]
        full_cfg = ck["full_cfg"]
        assert full_cfg["cfg"] == cfg and full_cfg["seed"] == seed and full_cfg["iters"] == iters, "resume with different settings"
        assert full_cfg["clean_sha256"] == dinfo["clean_sha256"] and full_cfg["noisy_sha256"] == dinfo["noisy_sha256"]
    else:
        full_cfg = dict(cfg=cfg, image=image, iters=iters, seed=seed, crop=crop, noise_variant=variant,
                        clean_sha256=dinfo["clean_sha256"], noisy_sha256=dinfo["noisy_sha256"])
        h = cfg_hash(full_cfg)
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(out_root, f"{ts}_{cfg['name']}_{image}_s{seed}_{h}{('_' + tag) if tag else ''}")
        os.makedirs(os.path.join(run_dir, "snapshots"), exist_ok=False)
        os.makedirs(os.path.join(run_dir, "checkpoints"), exist_ok=False)
        json.dump(dict(cfg, image=image, iters=iters, seed=seed, cfg_hash=h, monitor=monitor_mode,
                       workers=workers, ssim_every=ssim_every, ckpt_every=ckpt_every, sn_every=sn_every,
                       gpu_every=gpu_every, deterministic=deterministic, tf32=tf32, data=dinfo),
                  open(os.path.join(run_dir, "config.json"), "w"), indent=2, default=str)
    json.dump(dict(environment(dev), **res_info, resumed_from=resume),
              open(os.path.join(run_dir, f"env{'_resume_' + dt.datetime.now().strftime('%H%M%S') if resume else ''}.json"), "w"),
              indent=2, default=str)

    # ---- same RNG order as the baseline runner (seed -> [no noise draw] -> input -> network) ----
    data.seed_all(seed)
    img = clean
    _, H, W = img.shape
    depth = cfg["input"]["depth"]
    z = data.make_input(cfg["input"], depth, H, W)
    net = models.build(cfg, depth)
    net, z = net.to(dev), z.to(dev)
    y = torch.from_numpy(noisy)[None].to(dev)
    noisy_hwc = np.ascontiguousarray(noisy.transpose(1, 2, 0))
    if not resume:
        save_png(noisy, os.path.join(run_dir, "noisy.png"))
        save_png(img, os.path.join(run_dir, "clean.png"))
        json.dump(gaussian_settings(net), open(os.path.join(run_dir, "gaussian_upsampling.json"), "w"), indent=2)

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
    layers = conv3x3_layers(net)
    sn_cols = ["step"] + [f"{n}:{k}" for n, _, _, _ in layers for k in ("sigma_raw", "sigma_effective", "sigma_estimator")]

    mon = None if monitor_mode == "none" else Monitor(noisy_hwc, monitor_mode, workers, cfg.get("fbc_size", 0.2),
                                                     clean_chw=img)
    rows, last_net, psnr_noisy_last, i = [], None, 0.0, 0
    best = (-np.inf, None, -1)
    sn_rows, gpu_rows, start_step, t_prev = [], [], 0, 0.0
    peak_startup = None
    if resume:
        net.load_state_dict(ck["net"])
        opt.load_state_dict(ck["opt"])
        z = ck["z"].to(dev)
        z_saved, jitter = ck["z_saved"].to(dev), ck["jitter"].to(dev)
        out_avg = None if ck["out_avg"] is None else ck["out_avg"].to(dev)
        rows, i, psnr_noisy_last = ck["rows"], ck["i"], ck["psnr_noisy_last"]
        last_net = None if ck["last_net"] is None else [t.to(dev) for t in ck["last_net"]]
        best = (ck["best"][0], ck["best"][1], ck["best"][2])
        sn_rows, gpu_rows, t_prev, peak_startup = ck["sn_rows"], ck["gpu_rows"], ck["elapsed_s"], ck["peak_startup"]
        if mon is not None:
            mon.results.update(ck["mon_results"])
        start_step = ck["step"] + 1
        _set_rng_state(ck["rng"])
        out_np = None

    def save_ckpt(step):
        _drain(mon)
        ck_ = dict(version=CKPT_VERSION, run_dir=run_dir, full_cfg=full_cfg, step=step,
                   net=net.state_dict(), opt=opt.state_dict(), z=z.cpu(), z_saved=z_saved.cpu(),
                   jitter=jitter.cpu(), out_avg=None if out_avg is None else out_avg.cpu(),
                   rows=rows, i=i, psnr_noisy_last=psnr_noisy_last,
                   last_net=None if last_net is None else [t.cpu() for t in last_net],
                   best=best, sn_rows=sn_rows, gpu_rows=gpu_rows,
                   elapsed_s=t_prev + time.perf_counter() - t_start, peak_startup=peak_startup,
                   mon_results=dict(mon.results) if mon is not None else {}, rng=_rng_state(),
                   saved_at=dt.datetime.now().isoformat())
        p = os.path.join(run_dir, "checkpoints", f"ckpt_step{step:06d}.pt")
        torch.save(ck_, p + ".tmp")
        os.replace(p + ".tmp", p)
        return p

    last_ckpt = [resume]
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_start = time.perf_counter()
    for step in range(start_step, iters):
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
        if step in snaps:
            save_png(out_np, os.path.join(run_dir, "snapshots", f"iter_{step:05d}.png"))
        if p_gt > best[0]:
            best = (p_gt, out_np.copy(), step)
        if sn_every and step % sn_every == 0:          # logging only: reads weights before the update
            sn_rows.append(spectral_row(step, layers))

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
        if dev.type == "cuda" and step == 9 and peak_startup is None:
            torch.cuda.synchronize()
            peak_startup = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        rows.append([step, i, loss.item(), p_gt, p_noisy, p_ema, np.nan] + [np.nan] * 8 +
                    [int(fallback), time.perf_counter() - t0])
        if not fallback:
            i += 1
        if dev.type == "cuda" and gpu_every and step % gpu_every == 0:
            from dip import resources
            g = resources.gpu_status()
            gpu_rows.append([step, g["util"], g["used_MiB"], torch.cuda.memory_allocated() / 2**20,
                             torch.cuda.max_memory_allocated() / 2**20])
        if ckpt_every and (step + 1) % ckpt_every == 0 and step + 1 < iters:
            last_ckpt[0] = save_ckpt(step)
        if progress_every and (step % progress_every == 0 or step == iters - 1):   # logging only
            el = t_prev + time.perf_counter() - t_start
            done = step + 1 - start_step
            prog = dict(step=step, iters=iters, loss=rows[-1][2], psnr_gt=p_gt, best_psnr=float(best[0]),
                        best_step=int(best[2]), elapsed_s=el,
                        eta_s=(iters - step - 1) * (time.perf_counter() - t_start) / max(done, 1),
                        torch_alloc_MiB=(torch.cuda.memory_allocated() / 2**20) if dev.type == "cuda" else None,
                        last_checkpoint=os.path.basename(last_ckpt[0]) if last_ckpt[0] else None,
                        resumed=bool(resume), updated=dt.datetime.now().isoformat(timespec="seconds"))
            with open(os.path.join(run_dir, "progress.json.tmp"), "w") as fh:
                json.dump(prog, fh)
            os.replace(os.path.join(run_dir, "progress.json.tmp"), os.path.join(run_dir, "progress.json"))
        if stop_after is not None and step >= stop_after:   # test hook: simulate an interruption
            _drain(mon)
            if mon is not None and mon.pool is not None:
                mon.pool.shutdown()
            return run_dir, dict(interrupted_at=step)

    t_loop = time.perf_counter() - t_start
    results = mon.close() if mon is not None else {}
    t_total = time.perf_counter() - t_start + t_prev
    for r in rows:
        if r[0] in results:
            fbc, b, s, ratio, ss = results[r[0]]
            r[6] = ss
            r[7:12], r[12], r[13], r[14] = fbc, b, s, ratio

    log = np.array(rows, dtype=np.float64)
    assert np.array_equal(log[:, 0], np.arange(iters)), "log steps are not 0..iters-1"
    np.savetxt(os.path.join(run_dir, "log.csv"), log, delimiter=",", header=",".join(LOG_COLS),
               comments="", fmt="%.17g")
    if sn_rows:
        np.savetxt(os.path.join(run_dir, "spectral_norms.csv"), np.array(sn_rows), delimiter=",",
                   header=",".join(sn_cols), comments="", fmt="%.17g")
    if gpu_rows:
        np.savetxt(os.path.join(run_dir, "gpu_log.csv"), np.array(gpu_rows), delimiter=",",
                   header="step,gpu_util_pct,gpu_used_MiB_all_processes,torch_alloc_MiB,torch_peak_MiB",
                   comments="", fmt="%.6g")
    final = out_np
    if final is None:  # resumed exactly at the end
        final = best[1]
    np.save(os.path.join(run_dir, "final.npy"), final)
    save_png(final, os.path.join(run_dir, "final.png"))
    np.save(os.path.join(run_dir, "oracle_best.npy"), best[1])
    save_png(best[1], os.path.join(run_dir, "oracle_best.png"))
    torch.save(dict(net=net.state_dict(), step=iters - 1), os.path.join(run_dir, "checkpoints", "final_net.pt"))

    flat = np.full_like(img, 0.5)
    finite = np.isfinite(log[:, 14])
    summ = dict(run_dir=run_dir, config=cfg["name"], image=image, seed=seed, iters=iters,
                noise_variant=variant, n_params=models.n_trainable(net),
                input_psnr=metrics.psnr(img, noisy), input_ssim=metrics.ssim(img, noisy),
                flat_grey_psnr=metrics.psnr(img, flat), flat_grey_ssim=metrics.ssim(img, flat),
                final_psnr=float(log[-1, 3]), final_ssim=float(log[-1, 6]),
                oracle_step=int(best[2]), oracle_psnr=float(best[0]),
                n_fallbacks=int(log[:, 15].sum()),
                n_nan=dict(fbc=int(np.isnan(log[:, 7:12]).any(axis=1).sum()), blur=int(np.isnan(log[:, 12]).sum()),
                           sharp=int(np.isnan(log[:, 13]).sum()), ratio=int((~finite).sum())),
                s_per_iter_median=float(np.median(log[10:, 16])) if iters > 10 else float(np.median(log[:, 16])),
                loop_seconds=t_loop, total_seconds=t_total, resumed=bool(resume),
                monitor_wait_seconds=(mon.wait_s if mon else 0.0))
    if monitor_mode != "none" and iters > 0:
        st_step, st_i = stopping.stop_code(log[:, 1].astype(int), log[:, 14], num_iter=iters)
        summ["stop_code_eq8"] = dict(step=st_step, i=st_i,
                                     psnr=None if st_step is None else float(log[st_step, 3]))
        t = stopping.stop_paper(log[:, 14])
        summ["stop_paper_eq8"] = dict(t=t, psnr=None if t is None else float(log[t - 1, 3]))
    if dev.type == "cuda":
        summ["peak_gpu_mem_GiB_steady"] = torch.cuda.max_memory_allocated() / 2**30
        summ["peak_gpu_mem_GiB_startup"] = (peak_startup / 2**30) if peak_startup else None
        summ["peak_gpu_reserved_GiB"] = torch.cuda.max_memory_reserved() / 2**30
    json.dump(summ, open(os.path.join(run_dir, "summary.json"), "w"), indent=2)
    open(os.path.join(run_dir, "DONE"), "w").write(dt.datetime.now().isoformat())
    return run_dir, summ


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--processed", required=True)
    p.add_argument("--variant", default="A", choices=["A", "B", "field"])  # "field" = Part B Track B (line 32 only)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--iters", type=int, default=None)
    p.add_argument("--out-root", required=True)
    p.add_argument("--monitor", default="fast", choices=["fast", "original", "none"])
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--device", default=None)
    p.add_argument("--ssim-every", type=int, default=10)
    p.add_argument("--ckpt-every", type=int, default=0)
    p.add_argument("--sn-every", type=int, default=100)
    p.add_argument("--gpu-every", type=int, default=500)
    p.add_argument("--snapshots", default=None, help="comma-separated steps")
    p.add_argument("--resume", default=None)
    p.add_argument("--no-resource-check", action="store_true")
    p.add_argument("--tag", default="")
    p.add_argument("--progress-every", type=int, default=100)
    a = p.parse_args(argv)
    cfg = yaml.safe_load(open(a.config))
    iters = a.iters or cfg["num_iter"]
    snaps = [int(s) for s in a.snapshots.split(",")] if a.snapshots else None
    run_dir, summ = run(cfg, a.processed, a.seed, iters, a.out_root, a.variant, a.monitor, a.workers, a.device,
                        snapshots=snaps, ssim_every=a.ssim_every, ckpt_every=a.ckpt_every, sn_every=a.sn_every,
                        gpu_every=a.gpu_every, check_resources=not a.no_resource_check, tag=a.tag, resume=a.resume,
                        progress_every=a.progress_every)
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
