# Spectral bias in the Deep Image Prior for seismic denoising

**Paper (manuscript):** [Seismic_DIP_Spectral_Bias_Paper.pdf](Seismic_DIP_Spectral_Bias_Paper.pdf)

PyTorch study of how a convolutional decoder fitted to **one noisy image** (no pretraining, no training set) denoises seismic data, and how
its spectral bias can be measured, controlled and stopped.

The methods are those of **Shi et al. (2022, IJCV)** and are used unchanged: frequency-band correspondence (FBC), Lipschitz-capped
convolutions (λ), Gaussian upsampling (σ) and the blur/sharpness stopping rule. This repository contributes the seismic adaptation, the
experiment pipeline and tests, the no-reference diagnostics for field data, and the evaluation. See
[docs/CODE_PROVENANCE.md](docs/CODE_PROVENANCE.md).

## Results in brief

42 runs, 300,000 optimisation steps. PSNR is measured only where noise was added (σ = 25/255) and a reference exists.

| Configuration | λ | Upsampling | Marmousi2 final PSNR (dB), 10,000 steps, 3 seeds | Line 32 Track A final PSNR (dB), 5,000 steps, 2 seeds |
|:--|:-:|:--|:-:|:-:|
| Noisy input | – | – | 20.20 | 20.21 |
| A1 (decoder, no control) | off | bilinear | 20.57 ± 0.05 | 21.14 ± 0.14 |
| A2 (skip network, Ulyanov et al.) | – | bilinear | 21.33 ± 0.68 | 23.85 ± 1.61 |
| B14 (λ only) | 1.4 | bilinear | 25.92 ± 0.13 | **26.17 ± 0.03** |
| C (Gaussian only) | off | Gaussian, σ list | 20.24 ± 0.04 | 20.26 ± 0.00 |
| Dcode (released settings) | 1.8 | Gaussian, σ list | 23.67 ± 0.25 | 23.98 ± 0.09 |
| Dpaper (paper settings) | 2.0 | Gaussian, σ = 0.5 | **28.19 ± 0.07** | 23.38 ± 0.18 |

- The λ cap alone (A1 to B14) raised final PSNR by 5.35 dB on Marmousi2 and 5.03 dB on Track A.
- The best Marmousi2 configuration (Dpaper) did not transfer to the real section at 5,000 steps.
- The automatic stop fired in 37 of 42 runs. It never fired for B14 on Track A.
- On the original field data (Track B, no reference), Dpaper removed laterally coherent signal (residual coherence 0.71).

Limits: one crop per dataset, 2–3 seeds, and additive Gaussian noise. Only A1 to B14 and A1 to C change a single factor. All numbers are in
[docs/EXPECTED_RESULTS.md](docs/EXPECTED_RESULTS.md).

**Status:** the experiments were run with this code before it was repackaged. The packaged scripts have not yet been run end to end.

## 1 Requirements

- Linux or macOS with Python **3.12**, `git` and `curl`.
- A CUDA GPU. Each run needs about 2 GiB of GPU memory (A2: about 9 GiB). CPU-only works but is very slow (Section 5).
- About 15 GB of free disk space if all intermediate checkpoints are kept (estimate). They may be deleted after a run has finished.

```bash
git clone https://github.com/Prana-labs/Deep-Image-Prior-.git
cd Deep-Image-Prior-
python3.12 -m venv .venv && source .venv/bin/activate
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu126   # pick the build for your CUDA
pip install -r requirements.txt
```

`requirements-lock.txt` is the complete environment the results were produced with (Python 3.12.3, CUDA 12.6 build of PyTorch).

## 2 One command

```bash
PARALLEL=1 bash scripts/reproduce_all.sh
```

This runs every step below in order and writes everything inside the repository. It is safe to re-run: finished runs are skipped,
interrupted runs resume from their last checkpoint, and the preparation scripts refuse to overwrite their outputs.

## 3 Step by step

**3.1 Published code (read-only), pinned commits.**

```bash
bash scripts/setup_external.sh            # -> external/original_repo (Shi et al., ed2d371), external/reference_repos/deep-image-prior (042e0d4)
export DIP_ROOT="$(pwd)/external"         # required by every later step
```

**3.2 Data (checksums verified).**

```bash
bash scripts/download_data.sh
```

| Dataset | File | Source |
|:--|:--|:--|
| Marmousi2 | `Marmousi2_Research/dataset/raw/SYNTHETIC.segy` (8,286,324 B) | agl.uh.edu; Martin et al. (2006); CC BY 4.0 per the SEG distribution README |
| Line 32 | `Line32_Research/dataset/raw/CSDS32_1.SGY` (69,624,720 B) | USGS dataset 1978-015-FA-SE-001-39 (credit: U.S. Geological Survey) |

**3.3 Preparation and dataset figures.**

```bash
python Marmousi2_Research/scripts/prepare_marmousi2.py Marmousi2_Research       # crop CDP 1105-1616 x samples 100-611, p99.9 normalisation, noise sigma=25/255 seed 0
python Line32_Research/scripts/prepare_line32.py Line32_Research --crop C1        # crop traces 1760-2271 x samples 208-719; refuses corrupt/zeroed/truncated windows
mkdir -p Marmousi2_Research/metrics
python Marmousi2_Research/scripts/inspect_compatibility.py Marmousi2_Research baseline_code_snapshot external/original_repo/dataset/denoising/image_F16_512rgb.png
python Line32_Research/scripts/inspect_segy.py Line32_Research/inspection Line32_Research/dataset/raw/CSDS32_1.SGY
python scripts/make_dataset_figures.py
```

Each prepared array is recorded with its SHA-256 in `preprocessing_record.json`, and the loaders re-check these before every run.

**3.4 Tests (CPU, a few minutes).**

```bash
CUDA_VISIBLE_DEVICES="" python -m pytest -q baseline_code_snapshot/tests tests_seismic
```

The tests check bit-exact equivalence with the original network and metric code, the loaders (including refusal of modified data), the
runner on both tracks, and checkpoint/resume. They need the prepared data from 3.3.

**3.5 Experiments.**

```bash
python scripts/run_experiments.py --dataset marmousi2 --parallel 1     # 18 runs -> Marmousi2_Research/runs/full_20261128/
python scripts/run_experiments.py --dataset line32    --parallel 1     # 24 runs -> Line32_Research/runs/line32C1_track{A,B}_full_20261129/
```

- A quick check takes a few minutes: `python scripts/run_experiments.py --dataset marmousi2 --configs A1 --seeds 0 --iters 300`.
  Use a different `--id` for checks, so they do not mix with the full runs.
- Each run writes:
  - `log.csv`: per iteration — loss, PSNR against the reference and against the target, SSIM every 10 iterations, FBC bands 1–5,
    blur, sharpness, the ratio r, and backtracking flags;
  - `summary.json`: final, oracle and Eq. (8)-stop results;
  - `spectral_norms.csv`;
  - `final.npy` and `oracle_best.npy`;
  - snapshots and checkpoints.
- The stopping rule is evaluated offline on the logged ratio, so a run always continues to its full iteration count.

**3.6 Analysis.**

```bash
python Marmousi2_Research/scripts/make_full_figures.py Marmousi2_Research 20261128   # -> metrics/full_20261128_results.json, plots/full_20261128/
python Line32_Research/scripts/analyse_line32_full.py 20261129                        # -> metrics/full_20261129_trackA.json and _trackB.json, plots/full_20261129/
```

Track A and Track B are analysed by separate functions and written to separate files. Track B has no clean reference, so it reports
no-reference residual diagnostics, not PSNR/SSIM quality.

**3.7 Result tables and figures.**

```bash
python Paper/scripts/make_paper_tables.py     # -> Paper/tables/*.md, *.csv, NUMBERS.json
python Paper/scripts/make_paper_figures.py    # -> Paper/figures/*.png, FIGURE_SOURCES.json
```

Compare `Paper/tables/T3_*.md`, `T4_*.md` and `T5_*.md` with `docs/EXPECTED_RESULTS.md`.

## 4 Experiment definition

| Config. | Network | Lipschitz cap λ (estimator) | Upsampling | Input z | lr |
|:--|:--|:-:|:--|:--|:-:|
| A1 | Decoder of Shi et al. | off | bilinear | Fourier, 32 × 16 × 16 | 0.001 |
| A2 | Skip network of Ulyanov et al. | – | bilinear | noise, var 0.1, 32 × 512 × 512; jitter 1/30; EMA 0.99 | 0.01 |
| B14 | Decoder | 1.4 (exact SVD) | bilinear | Fourier | 0.001 |
| C | Decoder | off | Gaussian σ = (0.1, 0.1, 0.1, 0.5, 0.5) | Fourier | 0.001 |
| Dcode | Decoder | 1.8 (exact SVD) | Gaussian, same σ list | Fourier | 0.001 |
| Dpaper | Decoder (wrapped) | 2.0 (1-step power iteration) | Gaussian σ = 0.5 in all stages | noise U[0, 0.1), 32 × 16 × 16 | 0.001 |

All configurations share the following settings:
- Adam optimiser and MSE loss against the target.
- The original backtracking rule (restore the weights if the PSNR against the target drops by more than 5 dB).
- FBC with 5 bands.
- Blur/sharpness stopping with n = 100 and ε = 0.01, evaluated offline.

The noise is one realisation with σ = 25/255 (NumPy seed 0), repeated on the three channels and clipped to [0, 1]. The network seeds
(0, 1, 2) vary only the initialisation and the input. Files: `baseline_code_snapshot/configs/*.yaml`.

## 5 Run time

Measured on one data-centre GPU (48 GB) with one run at a time, 10,000 iterations, in minutes:

| A1 | A2 | B14 | C | Dcode | Dpaper |
|:-:|:-:|:-:|:-:|:-:|:-:|
| 15.7 | 28.6 | 23.4 | 15.5 | 37.8 | 22.6 |

- Marmousi2 (18 runs): about 7 h sequentially.
- Line 32 (24 runs at 5,000 iterations): about 5 h sequentially.
- `--parallel 3` runs three experiments at once on one GPU; the gain depends on the GPU.

## 6 Reproducibility notes

- Seeds, noise and data are fixed, and the data files are verified by SHA-256.
- GPU convolutions are not bit-reproducible, and repeated runs differed by 0.11–0.28 dB on average per iteration.
  The tests check bit-identical results on the CPU.
- Every run logs its configuration hash, environment (`env.json`) and resume points.
- The iteration count on line 32 (5,000) is half that of the paper by Shi et al. (10,000). This is a documented choice; Dpaper was still
  improving at 5,000.

## 7 Folder map

```
Deep-Image-Prior-/
├── README.md, requirements.txt, requirements-lock.txt
├── docs/                     EXPECTED_RESULTS.md, CODE_PROVENANCE.md
├── scripts/                  setup_external.sh, download_data.sh, run_experiments.py, make_dataset_figures.py, reproduce_all.sh
├── baseline_code_snapshot/   dip/ (training loop, metrics, models, stopping), configs/*.yaml, tests/
├── seismic_dip/              seismic loaders and runner
├── tests_seismic/            loader and runner tests
├── Marmousi2_Research/       scripts/ (prepare, inspect, figures), dataset/raw/ (URL, SHA-256)
├── Line32_Research/          scripts/ (prepare, inspect, analysis), dataset/raw/ (URL, SHA-256)
├── Paper/                    scripts for result tables and figures
└── external/                 created by setup_external.sh (published code, read-only)
```

## References

- Shi Z, Mettes P, Maji S, Snoek CGM (2022) On measuring and controlling the spectral bias of the deep image prior. International
  Journal of Computer Vision 130(4):885–908.
- Ulyanov D, Vedaldi A, Lempitsky V (2020) Deep image prior. International Journal of Computer Vision 128(7).
- Martin GS, Wiley R, Marfurt KJ (2006) Marmousi2: An elastic upgrade for Marmousi. The Leading Edge 25(2):156–166.
- U.S. Geological Survey (1978) US East Coast deep-water multichannel seismic line 32, dataset 1978-015-FA-SE-001-39.
