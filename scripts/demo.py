"""Interactive demo: classify phrase pairs in BOTH directions with a trained run and show
independent vs. reversal-equivariant decisions.

Usage:
  PYTHONPATH=src python scripts/demo.py --run results/demo/B_pair_s13 \
      --pair "short-range missiles" "Missiles" --pair "Two ladies" "Two women"
  (no --pair: reads pairs interactively, one "A | B" per line)
"""
from __future__ import annotations

import argparse
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

from dico.data import LABELS, REVERSE  # noqa: E402
from dico.predict import run_probs  # noqa: E402
from dico.train import decode  # noqa: E402

SHORT = {"EQUIVALENCE": "EQUIVALENCE", "FORWARD_ENTAILMENT": "FORWARD", "BACKWARD_ENTAILMENT": "BACKWARD",
         "NEGATIVE_OTHER": "NEGATIVE_OTHER"}


def show(run, pairs):
    from pathlib import Path
    a = [p[0] for p in pairs]
    b = [p[1] for p in pairs]
    # each pair in both directions, as two rows
    df = pd.DataFrame({"text1": a + b, "text2": b + a})
    p_ab, p_ba = run_probs(Path(run), df)
    ind = decode(p_ab, p_ba, "independent")
    eq = decode(p_ab, p_ba, "equivariant")
    n = len(pairs)
    for i, (x, y) in enumerate(pairs):
        print(f'\nA = "{x}"   B = "{y}"')
        for j, tag in [(i, "A,B"), (i + n, "B,A")]:
            probs = " ".join(f"{SHORT[l][:3]}={p_ab[j][k]:.2f}" for k, l in enumerate(LABELS))
            print(f"  p(.|{tag}) {probs}")
        fwd_i, bwd_i = ind[i], ind[i + n]
        ok_i = REVERSE[fwd_i] == bwd_i and fwd_i != "NEGATIVE_OTHER"
        print(f"  independent : A->B {SHORT[fwd_i]:<15} B->A {SHORT[bwd_i]:<15} "
              f"{'consistent' if ok_i else 'INCONSISTENT'}")
        print(f"  equivariant : A->B {SHORT[eq[i]]:<15} B->A {SHORT[eq[i + n]]:<15} "
              f"{'consistent' if REVERSE[eq[i]] == eq[i + n] else 'INCONSISTENT'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--pair", nargs=2, action="append", metavar=("A", "B"))
    args = ap.parse_args()
    if args.pair:
        show(args.run, args.pair)
        return
    print('Enter "phrase A | phrase B" (empty line to quit)')
    while True:
        line = input("> ").strip()
        if not line:
            break
        x, y = [s.strip() for s in line.split("|", 1)]
        show(args.run, [(x, y)])


if __name__ == "__main__":
    main()
