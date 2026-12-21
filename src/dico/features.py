"""Directional (asymmetric) lexical + WordNet features for phrase pairs.

Used by the feature-based baseline. Every feature f(A,B) has a mirrored
counterpart f(B,A), so a linear model can learn direction.
"""
from __future__ import annotations

import re

import numpy as np

try:
    from nltk.corpus import wordnet as wn
    wn.synsets("dog")
    _HAS_WN = True
except Exception:  # pragma: no cover
    _HAS_WN = False

STOP = set("a an the of in on at to for with by from and or 's is are was were be".split())
_tok = re.compile(r"[A-Za-z]+|\d+")


def toks(s: str):
    return [t.lower() for t in _tok.findall(s)]


def content(s: str):
    return [t for t in toks(s) if t not in STOP]


def _hyper_closure(word: str):
    if not _HAS_WN:
        return set()
    out = set()
    for syn in wn.synsets(word)[:3]:
        out.add(syn)
        out.update(syn.closure(lambda x: x.hypernyms() + x.instance_hypernyms(), depth=6))
    return out


def _synsets(word: str):
    return set(wn.synsets(word)[:3]) if _HAS_WN else set()


def _antonyms(word: str):
    if not _HAS_WN:
        return set()
    out = set()
    for syn in wn.synsets(word)[:3]:
        for lem in syn.lemmas():
            out.update(a.name().lower() for a in lem.antonyms())
    return out


def directional(a: str, b: str) -> list[float]:
    ta, tb = set(content(a)), set(content(b))
    inter = ta & tb
    fa = [
        len(inter) / max(len(ta), 1),            # fraction of A covered by B
        float(ta <= tb and len(ta) > 0),         # A's words subset of B's
        float(len(ta) < len(tb)),                # A shorter
    ]
    # does some word of B generalise (is hypernym of) a word of A?  -> A entails B
    hyp = 0.0
    syn_match = 0.0
    for wa in ta - inter:
        clos = _hyper_closure(wa)
        sa = _synsets(wa)
        for wb in tb - inter:
            sb = _synsets(wb)
            if sa & sb:
                syn_match = 1.0
            elif sb & clos:
                hyp = 1.0
    fa += [hyp, syn_match]
    return fa


def symmetric(a: str, b: str) -> list[float]:
    ta, tb = set(content(a)), set(content(b))
    inter, union = ta & tb, ta | tb
    ant = float(any(wb in _antonyms(wa) for wa in ta for wb in tb))
    na = set(t for t in toks(a) if t.isdigit())
    nb = set(t for t in toks(b) if t.isdigit())
    preps = {"in", "on", "at", "to", "for", "with", "by", "from", "against", "off", "into", "out", "over", "under"}
    pa, pb = set(toks(a)) & preps, set(toks(b)) & preps
    return [
        len(inter) / max(len(union), 1),
        float(a.lower().strip() == b.lower().strip()),
        ant,
        float(bool(na) and bool(nb) and na != nb),
        float(bool(pa) and bool(pb) and pa.isdisjoint(pb)),
        abs(len(ta) - len(tb)),
    ]


def featurize(df) -> np.ndarray:
    rows = []
    for a, b in zip(df["text1"], df["text2"]):
        rows.append(directional(a, b) + directional(b, a) + symmetric(a, b))
    return np.asarray(rows, dtype=np.float32)
