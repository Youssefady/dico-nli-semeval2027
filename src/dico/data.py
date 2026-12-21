"""Data loading, label utilities and grouped splits for DiCo-NLI (SemEval-2027 Task 2)."""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd

LABELS = ["EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"]
L2I = {l: i for i, l in enumerate(LABELS)}
# Deterministic reversal operator from the task definition. NEGATIVE_OTHER has no
# official reverse; we treat "no reversible relation" as closed under reversal
# (a modelling assumption, documented in the paper).
REVERSE = {
    "EQUIVALENCE": "EQUIVALENCE",
    "FORWARD_ENTAILMENT": "BACKWARD_ENTAILMENT",
    "BACKWARD_ENTAILMENT": "FORWARD_ENTAILMENT",
    "NEGATIVE_OTHER": "NEGATIVE_OTHER",
}
# Permutation that maps a probability vector over LABELS for (A,B) onto the
# label space of (B,A): p_rev[j] = p[REV_PERM[j]].
REV_PERM = np.array([L2I[REVERSE[l]] for l in LABELS])

REPO_ROOT = Path(__file__).resolve().parents[2]
OFFICIAL = Path(os.environ.get("DICO_OFFICIAL_DIR", REPO_ROOT / "official"))


def official_path(split: str, track: int, kind: str) -> Path:
    """kind in {participant_labeled, reference, submission_template, participant_unlabeled}."""
    return OFFICIAL / "final_data" / split / f"dico_nli_{split}_track{track}_{kind}.csv"


def load_split(split: str, track: int = 1) -> pd.DataFrame:
    """Load a labelled split. Only text1/text2/label/instance_id are used as model input;
    ids are kept solely to write predictions in the official format."""
    df = pd.read_csv(official_path(split, track, "participant_labeled"), keep_default_na=False)
    return df.reset_index(drop=True)


def load_unlabeled(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, keep_default_na=False)
    return df.reset_index(drop=True)


def grouped_holdout(df: pd.DataFrame, frac: float = 0.15, seed: int = 13):
    """Split by source pair (pair_id) so both directions of a pair stay together,
    mirroring the organizers' leakage-free split policy."""
    rng = np.random.RandomState(seed)
    groups = df["pair_id"].unique()
    rng.shuffle(groups)
    n_val = int(round(len(groups) * frac))
    val_groups = set(groups[:n_val])
    mask = df["pair_id"].isin(val_groups)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)


def find_reverse_index(df: pd.DataFrame) -> np.ndarray:
    """For each row, index of the row whose (text1,text2) is this row's (text2,text1), or -1.
    Matching uses the TEXTS ONLY (not ids or file structure), so it works on any input file."""
    key = {}
    for i, (a, b) in enumerate(zip(df["text1"], df["text2"])):
        key.setdefault((a, b), i)
    out = np.full(len(df), -1, dtype=int)
    for i, (a, b) in enumerate(zip(df["text1"], df["text2"])):
        j = key.get((b, a), -1)
        if j != -1 and j != i:
            out[i] = j
    return out


def write_predictions(df: pd.DataFrame, labels, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"instance_id": df["instance_id"], "label": list(labels)}).to_csv(path, index=False)
