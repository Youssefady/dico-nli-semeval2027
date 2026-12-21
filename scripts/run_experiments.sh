#!/usr/bin/env bash
# Trains every ablation config with every seed (sequentially; CPU-friendly).
# Usage: bash scripts/run_experiments.sh [configs...]   (default: all four)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src PYTHONHASHSEED=0
SEEDS="${SEEDS:-13 42 2027}"
CONFIGS="${*:-A_plain B_pair C_pair_cons D_full}"
for c in $CONFIGS; do
  for s in $SEEDS; do
    out="results/runs/${c}_s${s}"
    if [ -f "$out/probs_dev.npz" ]; then echo "[skip] $out"; continue; fi
    echo "[run] $c seed=$s"
    python -W ignore -m dico.train --config "configs/${c}.json" --seed "$s" --out "$out" 2>&1 \
      | grep --line-buffered -E '^\{|\[train\]' | tee "$out.log"
  done
done
