"""Generate LaTeX tables + number macros for the paper directly from results JSON files,
so every number in the paper is traceable to code output (no hand-copied numbers).

Usage: python scripts/make_paper_tables.py   -> paper/generated/{tables.tex,macros.tex}
"""
from __future__ import annotations

import json
from pathlib import Path

R = Path("results")
OUT = Path("paper/generated")
OUT.mkdir(parents=True, exist_ok=True)
base = json.loads((R / "baselines/summary.json").read_text())
summ = json.loads((R / "summary.json").read_text())
err = json.loads((R / "error_analysis/report.json").read_text())
lb_path = R / "leaderboard.json"
lb = json.loads(lb_path.read_text()) if lb_path.exists() else None

pc = lambda x: f"{100 * x:.1f}"
ms = lambda v: f"{100 * v['mean']:.1f}\\,$\\pm$\\,{100 * v['std']:.1f}"
NAMES = {"A_plain": "A: Cross-encoder", "B_pair": "B: A + pair training",
         "C_pair_cons": "C: B + consistency loss", "D_full": "D: C + lexical/WordNet fusion"}
macros = []


def mac(name, val):
    macros.append(f"\\newcommand{{\\{name}}}{{{val}}}")


# ---- Table: baselines + systems on dev (mean ± std over seeds, ensemble)
rows = []
for key, nm in [("majority", "Majority class"), ("tfidf_lr", "TF-IDF + LR"), ("lexical_wordnet_lr", "Lexical/WordNet + LR")]:
    b = base[key]
    rows.append(f"{nm} & {pc(b['weighted_f1'])} & {pc(b['soft_cons'])} & {pc(b['hard_cons'])} & -- \\\\")
rows.append("\\midrule")
for cfg in NAMES:
    for mode in ("independent", "equivariant"):
        k = f"{cfg}|dev|{mode}"
        if k not in summ:
            continue
        v = summ[k]
        tag = "ind." if mode == "independent" else "equi."
        rows.append(f"{NAMES[cfg]} ({tag}) & {ms(v['weighted_f1'])} & {ms(v['soft_cons'])} & {ms(v['hard_cons'])} & "
                    f"{pc(v['ensemble']['weighted_f1'])} / {pc(v['ensemble']['hard_cons'])} \\\\")
tab_main = r"""\begin{table*}[t]
\centering\small
\begin{tabular}{lcccc}
\toprule
System (decoding) & W-F1 & SoftCons & HardCons & Ens.\ W-F1 / HardCons \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Official-scorer results on the official Track~1 (English) development set (660 instances, 277 reversible pairs). Neural rows: mean\,$\pm$\,std over 3 seeds (13, 42, 2027); last column: probability-averaged 3-seed ensemble. ind.\ = independent argmax; equi.\ = reversal-equivariant decoding.}
\label{tab:main}
\end{table*}
"""
# ---- validation table (model selection split)
vrows = []
for cfg in NAMES:
    for mode in ("independent", "equivariant"):
        k = f"{cfg}|val|{mode}"
        if k in summ:
            v = summ[k]
            vrows.append(f"{NAMES[cfg]} ({'ind.' if mode == 'independent' else 'equi.'}) & {ms(v['weighted_f1'])} & "
                         f"{ms(v['soft_cons'])} & {ms(v['hard_cons'])} \\\\")
tab_val = r"""\begin{table}[t]
\centering\small
\resizebox{\columnwidth}{!}{%
\begin{tabular}{lccc}
\toprule
System & W-F1 & SoftCons & HardCons \\
\midrule
""" + "\n".join(vrows) + r"""
\bottomrule
\end{tabular}}
\caption{Internal validation split (15\% of training source pairs, grouped by \texttt{pair\_id}) used for epoch selection; mean\,$\pm$\,std over 3 seeds.}
\label{tab:val}
\end{table}
"""
# ---- per-class + error types
f1m, f1p = err["per_class_f1_main"], err["per_class_f1_plain"]
crow = " & ".join(["EQ", "FE", "BE", "NEG"])
tab_cls = r"""\begin{table}[t]
\centering\small
\begin{tabular}{lcccc}
\toprule
System & """ + crow + r""" \\
\midrule
A (ind., ens.) & """ + " & ".join(pc(f1p[c]) for c in ["EQ", "FE", "BE", "NEG"]) + r""" \\
B (equi., ens.) & """ + " & ".join(pc(f1m[c]) for c in ["EQ", "FE", "BE", "NEG"]) + r""" \\
\bottomrule
\end{tabular}
\caption{Per-class F1 on dev (seed ensembles).}
\label{tab:perclass}
\end{table}
"""
et = err["error_types_main"]
erows = "\n".join(f"{k.replace('<->', '$\\leftrightarrow$')} & {v} & {pc(v / err['n_errors_main'])} \\\\"
                  for k, v in sorted(et.items(), key=lambda x: -x[1]))
tab_err = r"""\begin{table}[t]
\centering\small
\begin{tabular}{lrr}
\toprule
Error type (system B) & Count & \% of errors \\
\midrule
""" + erows + r"""
\bottomrule
\end{tabular}
\caption{Error categories of the main system on dev.}
\label{tab:errtypes}
\end{table}
"""
ov = err["acc_by_overlap"]
orow = "\n".join(f"{k} & {v['n']} & {pc(v['correct_plain'])} & {pc(v['correct_main'])} \\\\" for k, v in ov.items())
tab_ov = r"""\begin{table}[t]
\centering\small
\begin{tabular}{lrcc}
\toprule
Content-word Jaccard & $n$ & Acc.\ A & Acc.\ B \\
\midrule
""" + orow + r"""
\bottomrule
\end{tabular}
\caption{Dev accuracy by lexical overlap between the two phrases.}
\label{tab:overlap}
\end{table}
"""
(OUT / "tables.tex").write_text("\n".join([tab_main, tab_val, tab_cls, tab_err, tab_ov]))

# ---- macros used in running text (main system = B_pair, selected on validation)
def cfgmac(prefix, cfg):
    for mode, m in [("independent", "Ind"), ("equivariant", "Equi")]:
        v = summ[f"{cfg}|dev|{mode}"]
        for met, short in [("weighted_f1", "wf"), ("soft_cons", "sc"), ("hard_cons", "hc")]:
            mac(f"{prefix}{m}{short}", pc(v[met]["mean"]))
            mac(f"{prefix}{m}{short}Std", pc(v[met]["std"]))
            mac(f"{prefix}{m}{short}Ens", pc(v["ensemble"][met]))
        vv = summ[f"{cfg}|val|{mode}"]
        mac(f"{prefix}{m}ValWf", pc(vv["weighted_f1"]["mean"])); mac(f"{prefix}{m}ValWfEns", pc(vv["ensemble"]["weighted_f1"]))
for prefix, cfg in [("A", "A_plain"), ("B", "B_pair"), ("C", "C_pair_cons"), ("D", "D_full")]:
    cfgmac(prefix, cfg)
mac("TfidfWf", pc(base["tfidf_lr"]["weighted_f1"])); mac("LexWf", pc(base["lexical_wordnet_lr"]["weighted_f1"]))
mac("MajWf", pc(base["majority"]["weighted_f1"]))
mac("TfidfHc", pc(base["tfidf_lr"]["hard_cons"])); mac("LexHc", pc(base["lexical_wordnet_lr"]["hard_cons"]))
mac("TfidfSc", pc(base["tfidf_lr"]["soft_cons"])); mac("LexSc", pc(base["lexical_wordnet_lr"]["soft_cons"]))
mac("NErrors", err["n_errors_main"]); mac("NFixed", err["fixed_by_main"]); mac("NBroken", err["broken_by_main"])
pi = err["plain_inconsistent_pairs"]
mac("PlainIncPairs", pi["inconsistent"]); mac("RevPairs", pi["total_reversible_pairs"])
for k, v in et.items():
    name = {"direction flip (FE<->BE)": "ErrFlip", "NEG vs related": "ErrNegGold", "related predicted NEG": "ErrNegPred",
            "EQ vs directional": "ErrEqDir"}[k]
    mac(name, v)
if lb:
    mac("LBwf", pc(lb["weighted_f1"])); mac("LBsc", pc(lb["soft_cons"])); mac("LBhc", pc(lb["hard_cons"]))
    mac("LBrank", lb.get("rank", "--"))
else:
    for m in ("LBwf", "LBsc", "LBhc", "LBrank"):
        mac(m, "\\textit{TBA}")
(OUT / "macros.tex").write_text("\n".join(macros) + "\n")
print("[tables] wrote", OUT)
