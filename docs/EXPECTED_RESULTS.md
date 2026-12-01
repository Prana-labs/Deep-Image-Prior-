# Expected results 

Use these numbers to check a reproduction. Values are the mean ± population standard deviation over seeds.

GPU convolution kernels are not bit-reproducible. In our own repeated runs, PSNR curves of the same configuration and seed differed by
0.11–0.28 dB on average per iteration. A reproduction should therefore agree to within a few tenths of a dB, not exactly. Larger differences
in the seed-sensitive cases are expected (A2; Track B C), and so is the late transient of Track A A2 seed 0.

The **Eq. (8) stop** columns use the automatic stopping rule of Shi et al. (2022): Eq. (8) in their paper.

## Marmousi2 (seeds 0, 1, 2; 10,000 iterations): `Marmousi2_Research/metrics/full_20261128_results.json`

| Configuration | PSNR, step 9,999 (dB) | SSIM, step 9,999 | Best PSNR (oracle, dB) | Mean best step | Eq. (8) stop steps (seeds 0, 1, 2) | PSNR at Eq. (8) stop (dB) | SSIM at Eq. (8) stop |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| Noisy input (baseline) | 20.20 | 0.304 | – | – | – | – | – |
| Flat grey 0.5 (baseline) | 23.12 | 0.530 | – | – | – | – | – |
| A1 | 20.57 ± 0.05 | 0.320 ± 0.003 | 27.89 ± 0.07 | 109 | 1885, 2043, 2093 | 22.11 ± 0.09 | 0.385 ± 0.003 |
| A2 | 21.33 ± 0.68 | 0.350 ± 0.027 | 29.32 ± 0.04 | 1144 | 2444, 613, 576 | 27.04 ± 0.22 | 0.665 ± 0.005 |
| B14 | 25.92 ± 0.13 | 0.569 ± 0.007 | 29.17 ± 0.09 | 475 | 4039, 3774, 3570 | 27.39 ± 0.12 | 0.640 ± 0.001 |
| C | 20.24 ± 0.04 | 0.305 ± 0.002 | 28.55 ± 0.09 | 61 | 1393, 1236, 1265 | 20.84 ± 0.17 | 0.327 ± 0.011 |
| Dcode | 23.67 ± 0.25 | 0.428 ± 0.007 | 28.42 ± 0.20 | 121 | 1668, 2026, 1974 | 25.02 ± 0.08 | 0.488 ± 0.003 |
| Dpaper | 28.19 ± 0.07 | 0.729 ± 0.008 | 28.20 ± 0.08 | 9905 | 947, 1402, 877 | 27.21 ± 0.32 | 0.694 ± 0.011 |

## Line 32, Track A: controlled noise (seeds 0, 1; 5,000 iterations): `Line32_Research/metrics/full_20261129_trackA.json`

| Configuration | PSNR, step 4,999 (dB) | SSIM, step 4,999 | Best PSNR (oracle, dB) | Mean best step | Eq. (8) stop steps (seeds 0, 1) | PSNR at Eq. (8) stop (dB) |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|
| Noisy input (baseline) | 20.21 | 0.580 | – | – | – | – |
| Flat grey 0.5 (baseline) | 18.19 | 0.159 | – | – | – | – |
| A1 | 21.14 ± 0.14 | 0.628 ± 0.005 | 26.72 ± 0.01 | 206 | 3120, 2842 | 22.05 ± 0.15 |
| A2 | 23.85 ± 1.61 | 0.727 ± 0.049 | 26.10 ± 0.01 | 1338 | 4573, 3527 | 23.61 ± 0.75 |
| B14 | 26.17 ± 0.03 | 0.809 ± 0.002 | 27.06 ± 0.02 | 1464 | did not fire | – |
| C | 20.26 ± 0.00 | 0.581 ± 0.000 | 26.58 ± 0.07 | 138 | 1599, 1564 | 20.76 ± 0.16 |
| Dcode | 23.98 ± 0.09 | 0.725 ± 0.002 | 26.43 ± 0.04 | 396 | 4551, 4605 | 24.07 ± 0.09 |
| Dpaper | 23.38 ± 0.18 | 0.616 ± 0.004 | 23.42 ± 0.17 | 4979 | 4283, did not fire | 23.16 (1 seed) |

## Line 32, Track B: original field data, no reference (seeds 0, 1; step 4,999): `Line32_Research/metrics/full_20261129_trackB.json`

No PSNR or SSIM quality is defined for Track B. These are no-reference diagnostics of the removed residual. Input lateral coherence: 0.892.

| Config. | SNR_est (dB) | Residual RMS / input RMS | Mean abs. local ρ | Residual lateral coherence | Output coherence | Transfer above band | Eq. (8) stop steps |
|:--|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
| A1 | 17.4 ± 1.2 | 0.13 | 0.10 | 0.06 | 0.920 | 1.10 | 875, 791 |
| A2 | 13.8 ± 0.1 | 0.20 | 0.06 | −0.11 | 0.960 | 1.10 | 4021, 4899 |
| B14 | 12.6 ± 0.3 | 0.23 | 0.05 | −0.11 | 0.974 | 1.03 | 1833, 2102 |
| C | 24.2 ± 4.6 | 0.07 | 0.18 | 0.67 | 0.893 | 1.02 | 2362, 2407 |
| Dcode | 14.1 ± 0.0 | 0.19 | 0.02 | −0.32 | 0.961 | 1.05 | did not fire |
| Dpaper | 3.4 ± 0.3 | 0.55 | 0.09 | 0.71 | 0.991 | 0.50 | 1102, 371 |
