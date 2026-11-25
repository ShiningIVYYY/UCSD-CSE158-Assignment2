#!/usr/bin/env bash
# Run workbook.ipynb top to bottom, export it to workbook.html, and check the HTML (run from repo root).
set -euo pipefail
jupyter nbconvert --to notebook --execute --inplace workbook.ipynb --ExecutePreprocessor.timeout=3600
jupyter nbconvert --to html workbook.ipynb --output workbook.html
python scripts/check_submission.py --skip-video
