"""Produce an official-format submission for ANY input CSV with text1/text2 columns
(e.g. the official test file released in the evaluation phase).

Ensembles the given run directories (each must contain best.pt + config.json) by
averaging probabilities, then applies reversal-equivariant decoding.

Usage:
  python -m dico.predict --runs results/final/B_pair_s13 results/final/B_pair_s42 results/final/B_pair_s2027 \
      --input path/to/test_participant_unlabeled.csv --output submission/predictions.csv
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer

from .data import load_unlabeled, write_predictions
from .train import DEVICE, CrossEncoder, Encoder, decode, predict_probs


def run_probs(run_dir: Path, df):
    cfg = json.loads((run_dir / "config.json").read_text())
    torch.set_num_threads(cfg.get("threads", 2))
    tok = AutoTokenizer.from_pretrained(cfg["model"])
    stats = None
    n_feats = 0
    if cfg["use_feats"]:
        z = np.load(run_dir / "feat_stats.npz")
        stats = (z["mu"], z["sd"])
        n_feats = len(z["mu"])
    enc = Encoder(tok, cfg["max_len"], cfg["use_feats"], stats)
    model = CrossEncoder(cfg["model"], n_feats).to(DEVICE)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=DEVICE))
    return predict_probs(model, enc, df)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="equivariant", choices=["equivariant", "independent"])
    a = ap.parse_args()
    df = load_unlabeled(a.input)
    outs = [run_probs(Path(r), df) for r in a.runs]
    p_ab = np.mean([o[0] for o in outs], 0)
    p_ba = np.mean([o[1] for o in outs], 0)
    pred = decode(p_ab, p_ba, a.mode)
    write_predictions(df, pred, a.output)
    print(f"[predict] wrote {len(pred)} predictions to {a.output}")


if __name__ == "__main__":
    main()
