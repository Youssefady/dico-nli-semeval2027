"""Thin wrapper around the OFFICIAL DiCo-NLI scorer (official/evaluation_functions).

All reported numbers in this project come from the official scorer; we never
re-implement the metrics.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

from .data import OFFICIAL, official_path

if str(OFFICIAL) not in sys.path:
    sys.path.insert(0, str(OFFICIAL))
from evaluation_functions.scorer import score_files  # noqa: E402  (official code)


def reference_for(df: pd.DataFrame, split: str, track: int = 1) -> Path:
    """Write the official reference rows restricted to df's instance ids (used for our
    internal validation split carved from train). Returns the path to a temp CSV."""
    ref = pd.read_csv(official_path(split, track, "reference"), keep_default_na=False)
    ref = ref[ref["instance_id"].isin(set(df["instance_id"]))]
    # keep reverse links only when the partner is present as well
    present = set(ref["instance_id"])
    ref.loc[~ref["reverse_pair_id"].isin(present), "reverse_pair_id"] = ""
    tmp = Path(tempfile.mkdtemp()) / "reference.csv"
    ref.to_csv(tmp, index=False)
    return tmp


def score(df: pd.DataFrame, labels, split: str, track: int = 1, out_dir: str | Path | None = None,
          full_split: bool = True) -> dict:
    """Score predictions for rows of df. If full_split, df must be the whole official split."""
    ref = official_path(split, track, "reference") if full_split else reference_for(df, split, track)
    tmp = Path(tempfile.mkdtemp()) / "predictions.csv"
    pd.DataFrame({"instance_id": df["instance_id"], "label": list(labels)}).to_csv(tmp, index=False)
    report = score_files(ref, tmp, output_dir=out_dir, write_outputs=out_dir is not None).to_dict()
    return report


def headline(report: dict) -> dict:
    """Extract the three official scores plus macro-F1/accuracy diagnostics."""
    flat = {}

    def walk(d, prefix=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, prefix + k + ".")
            else:
                flat[prefix + k] = v

    walk(report)
    pick = {}
    for want in ["weighted_f1", "soft_cons", "hard_cons", "macro_f1", "accuracy"]:
        for k, v in flat.items():
            if k.split(".")[-1] == want and isinstance(v, (int, float)):
                pick[want] = float(v)
                break
    return pick


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Score a prediction CSV with the official scorer")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--track", type=int, default=1)
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rep = score_files(official_path(a.split, a.track, "reference"), a.predictions, output_dir=a.out,
                      write_outputs=a.out is not None).to_dict()
    print(json.dumps(headline(rep), indent=2))
