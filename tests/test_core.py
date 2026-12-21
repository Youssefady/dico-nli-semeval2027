"""Fast unit tests (no model download needed).  Run: PYTHONPATH=src python -m pytest -q tests"""
import numpy as np
import pandas as pd

from dico.data import LABELS, REV_PERM, REVERSE, find_reverse_index, grouped_holdout
from dico.train import decode


def test_reverse_is_involution():
    for l in LABELS:
        assert REVERSE[REVERSE[l]] == l
    assert (REV_PERM[REV_PERM] == np.arange(4)).all()


def test_equivariant_decoding_is_consistent():
    rng = np.random.default_rng(0)
    p = rng.dirichlet(np.ones(4), size=(200, 2))
    p_ab, p_ba = p[:, 0], p[:, 1]
    fwd = decode(p_ab, p_ba, "equivariant")          # predictions for (A,B)
    bwd = decode(p_ba, p_ab, "equivariant")          # predictions for (B,A)
    assert all(REVERSE[a] == b for a, b in zip(fwd, bwd))


def test_grouped_split_keeps_pairs_together():
    df = pd.DataFrame({"pair_id": [1, 1, 2, 2, 3, 4, 4], "x": range(7)})
    tr, va = grouped_holdout(df, 0.5, 0)
    assert not set(tr.pair_id) & set(va.pair_id)


def test_find_reverse_uses_texts():
    df = pd.DataFrame({"text1": ["a", "b", "c"], "text2": ["b", "a", "d"]})
    assert list(find_reverse_index(df)) == [1, 0, -1]
