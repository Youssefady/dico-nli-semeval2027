"""Paper figures from results/summary.json, results/baselines/summary.json and the error analysis.
Usage: python -m dico.figures   -> results/figures/*.pdf|png
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

OUT = Path("results/figures")
BLUE, ORANGE = "#257de0", "#f47230"     # validated categorical slots 1-2
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "font.family": "DejaVu Sans"})


def systems_bar():
    base = json.loads(Path("results/baselines/summary.json").read_text())
    summ = json.loads(Path("results/summary.json").read_text())
    rows = [("Maj.", base["majority"]["weighted_f1"], base["majority"]["hard_cons"]),
            ("TF-IDF", base["tfidf_lr"]["weighted_f1"], base["tfidf_lr"]["hard_cons"]),
            ("Lex+WN", base["lexical_wordnet_lr"]["weighted_f1"], base["lexical_wordnet_lr"]["hard_cons"])]
    names = {"A_plain|dev|independent": "A", "B_pair|dev|equivariant": "B",
             "C_pair_cons|dev|equivariant": "C", "D_full|dev|equivariant": "D"}
    main_name = "B"
    errs = [(0, 0)] * 3
    for k, n in names.items():
        if k in summ:
            v = summ[k]
            rows.append((n, v["weighted_f1"]["mean"], v["hard_cons"]["mean"]))
            errs.append((v["weighted_f1"]["std"], v["hard_cons"]["std"]))
    lab = [r[0] for r in rows]
    x = np.arange(len(rows))
    w = 0.38
    fig, ax = plt.subplots(figsize=(3.4, 2.3), dpi=200)
    b1 = ax.bar(x - w / 2 - 0.01, [r[1] * 100 for r in rows], w, color=BLUE, label="Weighted F1",
                yerr=[e[0] * 100 for e in errs], error_kw=dict(lw=0.8, capsize=1.5, ecolor=TEXT2))
    b2 = ax.bar(x + w / 2 + 0.01, [r[2] * 100 for r in rows], w, color=ORANGE, label="HardCons",
                yerr=[e[1] * 100 for e in errs], error_kw=dict(lw=0.8, capsize=1.5, ecolor=TEXT2))
    ax.set_xticks(x, lab, fontsize=6.5)
    ax.set_ylabel("Dev score (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc="upper left", ncol=2, bbox_to_anchor=(0, 1.08))
    bi = lab.index(main_name)
    ax.annotate(f"{rows[bi][1] * 100:.1f}", (x[bi] - w / 2, rows[bi][1] * 100 + errs[bi][0] * 100 + 2), ha="center",
                fontsize=6, color=TEXT)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"systems_dev.{ext}")


def confusion():
    cm = pd.read_csv("results/error_analysis/confusion_main.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(2.6, 2.3), dpi=200)
    m = cm.values
    ax.imshow(m, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#f4f9ff", "#1757ac"]))
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=7,
                    color="white" if m[i, j] > m.max() * 0.55 else TEXT)
    ax.set_xticks(range(4), cm.columns, fontsize=7)
    ax.set_yticks(range(4), cm.index, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Gold")
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"confusion_main.{ext}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    systems_bar()
    confusion()
    print("[figures] written to", OUT)


if __name__ == "__main__":
    main()
