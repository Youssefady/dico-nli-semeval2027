"""Quantitative + qualitative error analysis on the official dev split.

Compares the main system (B_pair, selected on the validation split; seed-ensemble, equivariant decoding) with the
plain cross-encoder (A_plain, seed-ensemble, independent decoding).
Writes results/error_analysis/{report.md, confusion_*.csv, examples.csv, figures}.

Usage: python -m dico.error_analysis
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from .data import LABELS, load_split
from .features import content
from .train import decode

OUT = Path("results/error_analysis")
SHORT = {"EQUIVALENCE": "EQ", "FORWARD_ENTAILMENT": "FE", "BACKWARD_ENTAILMENT": "BE", "NEGATIVE_OTHER": "NEG"}


def ensemble(cfg):
    runs = sorted(Path("results/runs").glob(f"{cfg}_s*/probs_dev.npz"))
    zs = [np.load(r, allow_pickle=True) for r in runs]
    return np.mean([z["p_ab"] for z in zs], 0), np.mean([z["p_ba"] for z in zs], 0), len(zs)


def overlap(a, b):
    ta, tb = set(content(a)), set(content(b))
    return len(ta & tb) / max(len(ta | tb), 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = load_split("dev")
    pa, pb, n_main = ensemble("B_pair")
    qa, qb, n_base = ensemble("A_plain")
    dev["pred_main"] = decode(pa, pb, "equivariant")
    dev["pred_plain"] = decode(qa, qb, "independent")
    dev["conf_main"] = np.max(np.exp(np.log(pa + 1e-9) + np.log(pb[:, [0, 2, 1, 3]] + 1e-9)) /
                              np.exp(np.log(pa + 1e-9) + np.log(pb[:, [0, 2, 1, 3]] + 1e-9)).sum(1, keepdims=True), 1)
    dev["overlap"] = [overlap(a, b) for a, b in zip(dev["text1"], dev["text2"])]
    dev["len_max"] = [max(len(a.split()), len(b.split())) for a, b in zip(dev["text1"], dev["text2"])]
    dev["correct_main"] = dev["pred_main"] == dev["label"]
    dev["correct_plain"] = dev["pred_plain"] == dev["label"]

    rep = {}
    for sysname in ["main", "plain"]:
        cm = confusion_matrix(dev["label"], dev[f"pred_{sysname}"], labels=LABELS)
        pd.DataFrame(cm, index=[SHORT[l] for l in LABELS], columns=[SHORT[l] for l in LABELS]) \
            .to_csv(OUT / f"confusion_{sysname}.csv")
        rep[f"per_class_f1_{sysname}"] = dict(zip([SHORT[l] for l in LABELS],
                                                  f1_score(dev["label"], dev[f"pred_{sysname}"], labels=LABELS,
                                                           average=None).round(4).tolist()))
        rep[f"confusion_{sysname}"] = cm.tolist()

    # error categories for the main system
    err = dev[~dev["correct_main"]]
    def cat(r):
        g, p = r["label"], r["pred_main"]
        if {g, p} == {"FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT"}:
            return "direction flip (FE<->BE)"
        if "NEGATIVE_OTHER" in (g, p):
            return "NEG vs related" if g == "NEGATIVE_OTHER" else "related predicted NEG"
        return "EQ vs directional"
    dev.loc[err.index, "error_type"] = err.apply(cat, axis=1)
    rep["error_types_main"] = dev["error_type"].value_counts().to_dict()
    rep["n_errors_main"] = int(len(err))

    # accuracy by lexical-overlap bin and by length
    bins = pd.cut(dev["overlap"], [-0.01, 0.0, 0.34, 0.67, 1.0], labels=["0", "(0,.34]", "(.34,.67]", "(.67,1]"])
    rep["acc_by_overlap"] = dev.groupby(bins, observed=True)[["correct_main", "correct_plain"]].mean().round(4) \
        .assign(n=dev.groupby(bins, observed=True).size()).to_dict(orient="index")
    lbins = pd.cut(dev["len_max"], [0, 2, 4, 100], labels=["1-2", "3-4", "5+"])
    rep["acc_by_length"] = dev.groupby(lbins, observed=True)[["correct_main", "correct_plain"]].mean().round(4) \
        .assign(n=dev.groupby(lbins, observed=True).size()).to_dict(orient="index")

    # pair-level consistency of the plain system, from the OFFICIAL scorer's pair bookkeeping
    from .evaluate import score
    cons = score(dev, dev["pred_plain"], "dev")["consistency"]
    rep["plain_inconsistent_pairs"] = {"inconsistent": cons["reversible_pairs"] - cons["soft_consistent_pairs"],
                                       "total_reversible_pairs": cons["reversible_pairs"]}
    # calibration-ish: accuracy of main system in confidence bins
    cb = pd.cut(dev["conf_main"], [0, 0.5, 0.7, 0.9, 1.0])
    rep["acc_by_confidence"] = dev.groupby(cb, observed=True)["correct_main"].agg(["mean", "size"]).round(4) \
        .reset_index().astype(str).to_dict(orient="records")
    # fixed / broken examples
    fixed = dev[dev["correct_main"] & ~dev["correct_plain"]]
    broken = dev[~dev["correct_main"] & dev["correct_plain"]]
    rep["fixed_by_main"] = int(len(fixed))
    rep["broken_by_main"] = int(len(broken))
    cols = ["instance_id", "text1", "text2", "label", "pred_plain", "pred_main", "error_type", "conf_main"]
    ex = pd.concat([err.assign(error_type=dev.loc[err.index, "error_type"]).sort_values("conf_main" if "conf_main" in err else "label",
                                                                                      ascending=False)])
    dev.loc[err.index, cols].sort_values(["error_type", "conf_main"], ascending=[True, False]) \
        .to_csv(OUT / "errors_main.csv", index=False)
    fixed[cols].to_csv(OUT / "fixed_by_main.csv", index=False)
    rep["ensemble_sizes"] = {"main": n_main, "plain": n_base}
    (OUT / "report.json").write_text(json.dumps(rep, indent=2, default=str))
    print(json.dumps(rep, indent=2, default=str))


if __name__ == "__main__":
    main()
