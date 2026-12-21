"""Aggregate all runs: official scores per config x inference mode, mean/std over seeds,
plus a probability-averaged seed ensemble. Writes results/summary.json and results/summary.md.

Usage: python -m dico.aggregate
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .data import grouped_holdout, load_split, write_predictions
from .evaluate import headline, score
from .train import decode

RUNS = Path("results/runs")
CONFIG_NAMES = {
    "A_plain": "A: cross-encoder (given instances)",
    "B_pair": "B: + pair (both-direction) training",
    "C_pair_cons": "C: + consistency loss",
    "D_full": "D: + lexical/WordNet feature fusion",
}
METRICS = ["weighted_f1", "soft_cons", "hard_cons"]


def load(cfg_dir: Path, split: str):
    z = np.load(cfg_dir / f"probs_{split}.npz", allow_pickle=True)
    return z["p_ab"], z["p_ba"], z["instance_id"]


def main():
    train = load_split("train")
    _, val = grouped_holdout(train, 0.15, 13)
    dev = load_split("dev")
    frames = {"val": val, "dev": dev}
    per_seed = defaultdict(list)  # (cfg, split, mode) -> list of metric dicts
    probs = defaultdict(list)
    for d in sorted(RUNS.glob("*_s*")):
        if not d.is_dir() or not (d / "probs_dev.npz").exists():
            continue
        cfg = d.name.rsplit("_s", 1)[0]
        for split, df in frames.items():
            p_ab, p_ba, ids = load(d, split)
            assert list(ids) == list(df["instance_id"])
            probs[(cfg, split)].append((p_ab, p_ba))
            for mode in ("independent", "equivariant"):
                pred = decode(p_ab, p_ba, mode)
                rep = score(df, pred, split if split == "dev" else "train", full_split=(split == "dev"))
                per_seed[(cfg, split, mode)].append(headline(rep))
    summary = {}
    for (cfg, split, mode), lst in sorted(per_seed.items()):
        key = f"{cfg}|{split}|{mode}"
        summary[key] = {m: {"mean": float(np.mean([x[m] for x in lst])),
                            "std": float(np.std([x[m] for x in lst])), "n": len(lst)} for m in lst[0]}
        # seed ensemble (average probabilities)
        p_ab = np.mean([p[0] for p in probs[(cfg, split)]], 0)
        p_ba = np.mean([p[1] for p in probs[(cfg, split)]], 0)
        df = frames[split]
        pred = decode(p_ab, p_ba, mode)
        rep = score(df, pred, split if split == "dev" else "train", full_split=(split == "dev"))
        summary[key]["ensemble"] = headline(rep)
        if split == "dev":
            write_predictions(df, pred, Path("results/predictions") / f"{cfg}_{mode}_ensemble_dev.csv")
    Path("results/summary.json").write_text(json.dumps(summary, indent=2))

    lines = ["| System | Split | Inference | W-F1 | SoftCons | HardCons | Ens. W-F1 | Ens. HardCons |",
             "|---|---|---|---|---|---|---|---|"]
    for key, v in summary.items():
        cfg, split, mode = key.split("|")
        cell = lambda m: f"{100 * v[m]['mean']:.1f} ± {100 * v[m]['std']:.1f}"
        lines.append(f"| {CONFIG_NAMES.get(cfg, cfg)} | {split} | {mode} | {cell('weighted_f1')} | "
                     f"{cell('soft_cons')} | {cell('hard_cons')} | {100 * v['ensemble']['weighted_f1']:.1f} | "
                     f"{100 * v['ensemble']['hard_cons']:.1f} |")
    Path("results/summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
