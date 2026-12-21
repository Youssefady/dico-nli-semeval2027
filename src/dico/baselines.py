"""Simple baselines: majority class, TF-IDF + logistic regression, lexical/WordNet features + LR.

Usage:  python -m dico.baselines --out results/baselines
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from .data import LABELS, load_split, write_predictions
from .evaluate import headline, score
from .features import featurize


def majority(train, test):
    lab = train["label"].value_counts().idxmax()
    return [lab] * len(test)


def tfidf_lr(train, test, seed):
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=2, sublinear_tf=True)
    vec.fit(list(train["text1"]) + list(train["text2"]))

    def X(df):  # asymmetric representation: [A ; B ; A - B]
        a, b = vec.transform(df["text1"]), vec.transform(df["text2"])
        return sp.hstack([a, b, a - b]).tocsr()

    clf = LogisticRegression(max_iter=3000, C=2.0, random_state=seed)
    clf.fit(X(train), train["label"])
    return list(clf.predict(X(test)))


def feature_lr(train, test, seed):
    sc = StandardScaler()
    xtr = sc.fit_transform(featurize(train))
    xte = sc.transform(featurize(test))
    clf = LogisticRegression(max_iter=3000, C=1.0, random_state=seed)
    clf.fit(xtr, train["label"])
    return list(clf.predict(xte))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--track", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--out", default="results/baselines")
    a = ap.parse_args()
    np.random.seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    train, dev = load_split("train", a.track), load_split("dev", a.track)
    res = {}
    for name, fn in [("majority", lambda: majority(train, dev)),
                     ("tfidf_lr", lambda: tfidf_lr(train, dev, a.seed)),
                     ("lexical_wordnet_lr", lambda: feature_lr(train, dev, a.seed))]:
        pred = fn()
        write_predictions(dev, pred, out / f"{name}_dev_track{a.track}.csv")
        res[name] = headline(score(dev, pred, "dev", a.track, out_dir=out / f"{name}_scores"))
        print(name, json.dumps(res[name]))
    (out / "summary.json").write_text(json.dumps(res, indent=2))
    assert set(LABELS) >= set(train["label"])


if __name__ == "__main__":
    main()
