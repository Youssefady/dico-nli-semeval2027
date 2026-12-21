"""Reversal-aware cross-encoder for DiCo-NLI.

Components (each switchable for ablations):
  --pair_training        train on source pairs, feeding BOTH directions (A,B,y) and (B,A,rev(y))
  --cons_weight L        symmetric-KL consistency regulariser between p(.|A,B) and P_rev p(.|B,A)
  --use_feats            fuse directional lexical/WordNet features into the classifier head
Inference variants are computed post hoc from the saved probabilities (see dico.infer):
  independent  argmax p(.|A,B)
  equivariant  argmax [log p(.|A,B) + log P_rev p(.|B,A)]   (consistent by construction)

Usage: python -m dico.train --config configs/full.json --seed 13 --out results/runs/full_s13
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

from .data import L2I, LABELS, REV_PERM, REVERSE, grouped_holdout, load_split
from .features import featurize

def _device():
    """Device from env DICO_DEVICE: "cpu" (default, used for all reported results), "cuda" or "auto"."""
    want = os.environ.get("DICO_DEVICE", "cpu").lower()
    if want == "auto":
        want = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(want)


DEVICE = _device()

DEFAULTS = dict(model="models/spacy-roberta-base", lr=3e-5, head_lr=1e-3, batch_size=16, epochs=5,
                max_len=48, warmup=0.1, weight_decay=0.01, pair_training=False, cons_weight=0.0,
                use_feats=False, val_frac=0.15, split_seed=13, track=1, threads=2, train_on="train_sub")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


class CrossEncoder(nn.Module):
    def __init__(self, name: str, n_feats: int = 0):
        super().__init__()
        self.enc = AutoModel.from_pretrained(name)
        h = self.enc.config.hidden_size
        self.drop = nn.Dropout(0.1)
        self.n_feats = n_feats
        self.feat_proj = nn.Sequential(nn.Linear(n_feats, 64), nn.GELU()) if n_feats else None
        self.head = nn.Linear(h + (64 if n_feats else 0), len(LABELS))

    def forward(self, input_ids, attention_mask, feats=None):
        out = self.enc(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        x = out[:, 0]  # <s> token
        if self.feat_proj is not None:
            x = torch.cat([x, self.feat_proj(feats)], dim=-1)
        return self.head(self.drop(x))


class Encoder:
    """Tokenises (A,B) pairs and attaches standardised features, caching per text pair."""

    def __init__(self, tok, max_len, use_feats, feat_stats=None):
        self.tok, self.max_len, self.use_feats = tok, max_len, use_feats
        self.mu, self.sd = feat_stats if feat_stats else (None, None)

    def fit_feats(self, a, b):
        import pandas as pd
        f = featurize(pd.DataFrame({"text1": a, "text2": b}))
        self.mu, self.sd = f.mean(0), f.std(0) + 1e-6

    def __call__(self, a, b):
        enc = self.tok(list(a), list(b), padding=True, truncation=True, max_length=self.max_len,
                       return_tensors="pt")
        feats = None
        if self.use_feats:
            import pandas as pd
            f = featurize(pd.DataFrame({"text1": list(a), "text2": list(b)}))
            feats = torch.tensor((f - self.mu) / self.sd, dtype=torch.float32)
        if feats is not None:
            feats = feats.to(DEVICE)
        return enc["input_ids"].to(DEVICE), enc["attention_mask"].to(DEVICE), feats


def build_units(df, pair_training: bool):
    """Return list of (A, B, label). With pair_training, one unit per source pair
    (both directions are produced in the training step)."""
    if not pair_training:
        return list(zip(df["text1"], df["text2"], df["label"]))
    units, seen = [], set()
    for a, b, y, pid in zip(df["text1"], df["text2"], df["label"], df["pair_id"]):
        if pid in seen:
            continue
        seen.add(pid)
        units.append((a, b, y))
    return units


@torch.no_grad()
def predict_probs(model, encoder, df, bs=64):
    """Returns P_ab (n,4) = p(.|text1,text2) and P_ba (n,4) = p(.|text2,text1)."""
    model.eval()
    outs = []
    for a_col, b_col in [("text1", "text2"), ("text2", "text1")]:
        ps = []
        for i in range(0, len(df), bs):
            a, b = df[a_col].iloc[i:i + bs], df[b_col].iloc[i:i + bs]
            ids, m, f = encoder(a, b)
            ps.append(F.softmax(model(ids, m, f), -1).float().cpu().numpy())
        outs.append(np.concatenate(ps))
    return outs[0], outs[1]


def decode(p_ab, p_ba, mode: str):
    if mode == "independent":
        return np.array(LABELS)[p_ab.argmax(1)]
    if mode == "equivariant":
        s = np.log(p_ab + 1e-9) + np.log(p_ba[:, REV_PERM] + 1e-9)
        return np.array(LABELS)[s.argmax(1)]
    raise ValueError(mode)


def wf1(gold, pred):
    from sklearn.metrics import f1_score
    return f1_score(gold, pred, average="weighted")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", required=True)
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k}", type=type(v) if not isinstance(v, bool) else (lambda s: s.lower() in ("1", "true", "yes")),
                        default=None)
    args = ap.parse_args()
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))
    for k in DEFAULTS:
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    cfg["seed"] = args.seed
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    torch.set_num_threads(cfg["threads"])
    set_seed(args.seed)

    full_train = load_split("train", cfg["track"])
    train_sub, val = grouped_holdout(full_train, cfg["val_frac"], cfg["split_seed"])
    dev = load_split("dev", cfg["track"])
    train_df = {"train_sub": train_sub, "train": full_train}[cfg["train_on"]]

    tok = AutoTokenizer.from_pretrained(cfg["model"])
    encoder = Encoder(tok, cfg["max_len"], cfg["use_feats"])
    n_feats = 0
    if cfg["use_feats"]:
        encoder.fit_feats(list(train_df["text1"]), list(train_df["text2"]))
        n_feats = len(encoder.mu)
    model = CrossEncoder(cfg["model"], n_feats).to(DEVICE)
    print(f"[train] device = {DEVICE}", flush=True)

    units = build_units(train_df, cfg["pair_training"])
    steps_per_epoch = math.ceil(len(units) / cfg["batch_size"])
    total = steps_per_epoch * cfg["epochs"]
    enc_params = list(model.enc.parameters())
    other = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_params, "lr": cfg["lr"]},
                             {"params": other, "lr": cfg["head_lr"]}], weight_decay=cfg["weight_decay"])
    sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * total), total)
    rng = random.Random(args.seed)
    rev_idx = torch.tensor(REV_PERM, device=DEVICE)

    best, log = -1.0, []
    t0 = time.time()
    for ep in range(cfg["epochs"]):
        model.train()
        rng.shuffle(units)
        tot_loss = 0.0
        for s in range(steps_per_epoch):
            batch = units[s * cfg["batch_size"]:(s + 1) * cfg["batch_size"]]
            a, b, y = zip(*batch)
            y = torch.tensor([L2I[l] for l in y], device=DEVICE)
            if cfg["pair_training"]:
                yr = torch.tensor([L2I[REVERSE[LABELS[i]]] for i in y.tolist()], device=DEVICE)
                ids, m, f = encoder(list(a) + list(b), list(b) + list(a))
                logits = model(ids, m, f)
                la, lb = logits[: len(a)], logits[len(a):]
                loss = 0.5 * (F.cross_entropy(la, y) + F.cross_entropy(lb, yr))
                if cfg["cons_weight"] > 0:
                    lpa = F.log_softmax(la, -1)
                    lpb = F.log_softmax(lb, -1)[:, rev_idx]  # map (B,A) dist into (A,B) label space
                    kl = 0.5 * (F.kl_div(lpb, lpa, log_target=True, reduction="batchmean")
                                + F.kl_div(lpa, lpb, log_target=True, reduction="batchmean"))
                    loss = loss + cfg["cons_weight"] * kl
            else:
                ids, m, f = encoder(a, b)
                loss = F.cross_entropy(model(ids, m, f), y)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_loss += loss.item()
        p_ab, p_ba = predict_probs(model, encoder, val)
        scores = {m_: wf1(val["label"], decode(p_ab, p_ba, m_)) for m_ in ("independent", "equivariant")}
        sel = scores["equivariant"] if cfg["pair_training"] else scores["independent"]
        log.append(dict(epoch=ep + 1, loss=tot_loss / steps_per_epoch, val_wf1=scores,
                        minutes=(time.time() - t0) / 60))
        print(json.dumps(log[-1]), flush=True)
        if sel > best:
            best = sel
            torch.save(model.state_dict(), out / "best.pt")
    model.load_state_dict(torch.load(out / "best.pt", map_location=DEVICE))
    for name, df in [("val", val), ("dev", dev)]:
        p_ab, p_ba = predict_probs(model, encoder, df)
        np.savez(out / f"probs_{name}.npz", p_ab=p_ab, p_ba=p_ba, instance_id=df["instance_id"].values)
    if cfg["use_feats"]:
        np.savez(out / "feat_stats.npz", mu=encoder.mu, sd=encoder.sd)
    (out / "train_log.json").write_text(json.dumps(log, indent=2))
    if os.environ.get("DICO_KEEP_CKPT", "1") == "0":
        (out / "best.pt").unlink()
    print(f"[train] done in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
