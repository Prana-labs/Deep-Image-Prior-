#!/usr/bin/env bash
# End-to-end reproduction: setup -> data -> preparation -> tests -> 42 runs -> analysis -> paper tables and figures.
# Run from anywhere; everything is written inside the repository. Needs a CUDA GPU for reasonable run times (README.md, section 5).
# Optional: PARALLEL=3 (runs at the same time on one GPU), SKIP_RUNS=1 (only redo the analysis).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}
PAR=${PARALLEL:-1}

bash scripts/setup_external.sh
export DIP_ROOT="$(pwd)/external"
bash scripts/download_data.sh

# 1. data preparation (refuses to overwrite existing outputs)
mkdir -p Marmousi2_Research/metrics Line32_Research/metrics
[ -f Marmousi2_Research/dataset/processed/preprocessing_record.json ] || $PY Marmousi2_Research/scripts/prepare_marmousi2.py Marmousi2_Research
[ -f Line32_Research/dataset/processed/C1/preprocessing_record.json ] || $PY Line32_Research/scripts/prepare_line32.py Line32_Research --crop C1
$PY Marmousi2_Research/scripts/inspect_compatibility.py Marmousi2_Research baseline_code_snapshot external/original_repo/dataset/denoising/image_F16_512rgb.png
$PY Line32_Research/scripts/inspect_segy.py Line32_Research/inspection Line32_Research/dataset/raw/CSDS32_1.SGY
$PY scripts/make_dataset_figures.py

# 2. tests (CPU; equivalence with the original code, loaders, runner, resume)
CUDA_VISIBLE_DEVICES="" $PY -m pytest -q baseline_code_snapshot/tests tests_seismic

# 3. experiments: 18 Marmousi2 runs (10,000 it.) and 24 line-32 runs (5,000 it.)
if [ "${SKIP_RUNS:-0}" != 1 ]; then
  $PY scripts/run_experiments.py --dataset marmousi2 --parallel "$PAR"
  $PY scripts/run_experiments.py --dataset line32 --parallel "$PAR"
fi

# 4. analysis (Marmousi2 results JSON and figures; line-32 Track A and Track B, kept separate)
$PY Marmousi2_Research/scripts/make_full_figures.py Marmousi2_Research 20261128
$PY Line32_Research/scripts/analyse_line32_full.py 20261129

# 5. paper tables and figures
$PY Paper/scripts/make_paper_tables.py
$PY Paper/scripts/make_paper_figures.py
echo "Done. Compare Paper/tables/*.md with docs/EXPECTED_RESULTS.md"
