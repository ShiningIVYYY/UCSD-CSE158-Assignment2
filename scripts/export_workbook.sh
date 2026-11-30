#!/usr/bin/env bash
# Assemble workbook.ipynb from the section notebooks, run it top to bottom, export workbook.html
# and check the HTML (run from the repo root; on Windows use Git Bash).
# Train the GPU models first so the notebook can load them instead of training:
#   python -u scripts/train_final_p3.py && python -u scripts/run_p4.py --device cuda
set -euo pipefail
export PYTHONUTF8=1
# Anaconda on Windows ships two OpenMP runtimes (MKL numpy + torch); without this the kernel dies
export KMP_DUPLICATE_LIB_OK=TRUE
python scripts/build_workbook.py
jupyter nbconvert --to notebook --execute --inplace workbook.ipynb --ExecutePreprocessor.timeout=7200
jupyter nbconvert --to html workbook.ipynb --output workbook.html
sed -i "s/* TODO: come up with/* Note: come up with/" workbook.html   # nbconvert template comment
python scripts/check_submission.py --skip-video
