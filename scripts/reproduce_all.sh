#!/usr/bin/env bash
# Reproduces every number in the paper from scratch (CPU, ~2 h on 2 cores).
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONHASHSEED=0 NLTK_ALLOW_PROXIED_URLOPEN=1
bash scripts/setup_resources.sh
python -m pytest -q tests
python -m dico.baselines --out results/baselines
bash scripts/run_experiments.sh
python -m dico.aggregate
python -m dico.error_analysis
python -m dico.figures
echo "[reproduce] all results in results/ (see results/summary.md)"
