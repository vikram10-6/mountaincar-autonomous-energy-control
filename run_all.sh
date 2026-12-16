#!/usr/bin/env bash
# Reproduce every result in this repository from scratch (about 5 minutes on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"

rm -rf outputs/models outputs/metrics outputs/plots outputs/logs
mkdir -p outputs/models outputs/metrics outputs/plots outputs/logs

$PY -m src.train --stage all --workers 2   # hyperparameter selection + 5-seed final training
$PY -m src.policy_network                  # PyTorch distilled policy (validation seeds only)
$PY -m src.evaluate                        # one-time held-out test evaluation + baselines
$PY -m src.key_results                     # one JSON with every number quoted in the report/slides
$PY -m src.plots                           # figures from saved metrics
$PY -m pytest -q                           # automated tests
