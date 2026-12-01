# Code provenance: what is published, what is ours

| Folder / file | Origin | Changes |
|:--|:--|:--|
| `external/original_repo` (fetched by `scripts/setup_external.sh`) | Shi et al. (2022), github.com/shizenglin/Measure-and-Control-Spectral-Bias, commit `ed2d371` | None; used read-only |
| `external/reference_repos/deep-image-prior` | Ulyanov et al. (2018, 2020), github.com/DmitryUlyanov/deep-image-prior, commit `042e0d4` | None; used read-only |
| `baseline_code_snapshot/dip/` | Our reimplementation of the experiment loop of the released `denoising.py` | Imports the original `decoder`, `SpectralNorm` and Gaussian upsampler unchanged (`dip/orig.py`). Faster but numerically equivalent metric code (FBC, blur, sharpness): equivalence tests in `baseline_code_snapshot/tests/`. `dip/spectral.py` adds selectable spectral-norm estimators; the exact SVD reproduces the original bit for bit. `dip/models.py` builds the Dpaper variant (paper's σ = 0.5 in all stages, 1-step power iteration) by wrapping the original decoder. |
| `baseline_code_snapshot/configs/*.yaml` | The six experiment configurations (A1, A2, B14, C, Dcode, Dpaper) | Unchanged for the seismic study; only the iteration count and seeds are passed on the command line |
| `seismic_dip/` | Ours: seismic extension | `data_seismic.py` (Marmousi2 loader with SHA-256 checks), `data_line32.py` (line-32 loader for Track A `A` and Track B `field`), `seismic_runner.py` (runner with checkpoint/resume, spectral-norm and GPU logging), `guards.py` (optional GPU-occupancy guard for a shared machine) |
| `Marmousi2_Research/scripts/prepare_marmousi2.py` | Ours | SEG-Y reading, crop CDP 1105–1616 × samples 100–611, p99.9 normalisation, noise (σ = 25/255, seed 0) |
| `Marmousi2_Research/scripts/inspect_compatibility.py` | Ours | Dataset figures and pipeline compatibility checks (Figs. 1, 2 of the report) |
| `Marmousi2_Research/scripts/make_full_figures.py` | Ours | Marmousi2 results JSON and report figures |
| `Line32_Research/scripts/prepare_line32.py` | Ours | Crop C1 (traces 1760–2271, samples 208–719); refuses any window with corrupt, zeroed or truncated samples; Track A noise |
| `Line32_Research/scripts/inspect_segy.py` | Ours | Read-only SEG-Y inspection and quicklook (Fig. 3) |
| `Line32_Research/scripts/analyse_line32_full.py` | Ours | Track A metrics and Track B no-reference diagnostics; figures |
| `scripts/` | Ours (written for this repository) | Setup, download, experiment driver, dataset figures, end-to-end script |
| `Paper/` | Ours | Scripts that build the result tables and figures |
| `tests_seismic/`, `baseline_code_snapshot/tests/` | Ours | Equivalence tests against the original code; loader and runner tests |

## Differences between this repository and the code as run

Only path handling and comments differ (inline comments were removed); no computation was changed:
- `analyse_line32_full.py` reads runs from `Line32_Research/runs/`.
- The paper scripts use the repository root (or `$SEISMIC_DIP_ROOT`) instead of a fixed path.
- Machine-specific orchestration is replaced by the
  single portable driver `scripts/run_experiments.py`, which calls the runner with the same arguments.
