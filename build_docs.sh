#!/usr/bin/env bash
# Rebuild the report, notebook, slide assets and presentation from saved outputs (run ./run_all.sh first).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
$PY scripts/build_report.py          # docs/technical_report.pdf
$PY scripts/build_notebook.py        # notebooks/analysis.ipynb (executed)
$PY scripts/make_slide_assets.py     # presentation/assets/*.png
# Presentation needs Node.js with: npm install pptxgenjs react react-dom react-icons sharp
# and the pptx skill's apply_theme.js (set PPTX_APPLY_THEME=/path/to/apply_theme.js if elsewhere).
NODE_PATH="${NODE_PATH:-$(npm root -g)}" node scripts/build_presentation.js
