# Reversal-Equivariant Cross-Encoders for DiCo-NLI (SemEval-2027 Task 2, Track 1 English)

System for [SemEval-2027 Task 2: Directional-Consistent Fine-Grained NLI (DiCo-NLI)](https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI).
Given an ordered phrase pair *(A, B)*, predict `EQUIVALENCE`, `FORWARD_ENTAILMENT`, `BACKWARD_ENTAILMENT` or
`NEGATIVE_OTHER`; predictions for *(A, B)* and *(B, A)* must be compatible under the reversal map
(EQ↔EQ, FE↔BE). Official metrics: **Weighted F1**, **SoftCons**, **HardCons**.

**Author:** Youssef Fady (team of one) · **Course:** NLP, Fall 2026 · **CodaBench team name:** `<COURSE-CODE>-YoussefFady` *(fill in)*

---

## 1. Method in one paragraph

A RoBERTa-base cross-encoder is fine-tuned with up to three task-specific additions, each switchable for ablation (only #1 is in the submitted system; #2 and #3 are negative ablations):

1. **Pair (both-direction) training**: every *source pair* is fed in both directions in the same step,
   `(A,B,y)` and `(B,A,rev(y))`.
2. **Consistency regulariser**: symmetric KL between `p(·|A,B)` and the label-permuted `p(·|B,A)`.
3. **Lexical/WordNet feature fusion**: 16 directional features (coverage, subset, WordNet hypernymy/synonymy,
   antonymy, number/preposition mismatch) are projected and concatenated with the `<s>` representation.

At inference, **reversal-equivariant decoding** scores each instance as
`argmax_y [log p(y|A,B) + log p(rev(y)|B,A)]`. This needs only the instance itself (no test-set structure or ids),
and it guarantees that the predictions for (A,B) and (B,A) are mutually compatible (``tests/test_core.py` checks this property).

## 2. Results (official scorer, Track 1 English, official **dev** split)

All numbers below are produced by the scripts in this repo; the table is generated into
`results/summary.md` by `python -m dico.aggregate` (mean ± std over seeds 13/42/2027 + 3-seed ensemble).
The baselines are in `results/baselines/summary.json`.

| System | Decoding | W-F1 | SoftCons | HardCons | Ensemble W-F1 / HardCons |
|---|---|---|---|---|---|
| Majority class | – | 12.9 | 0.0 | 0.0 | – |
| TF-IDF + LR | – | 52.7 | 84.1 | 55.6 | – |
| Lexical/WordNet + LR | – | 55.2 | 86.6 | 58.8 | – |
| A: cross-encoder | independent | 68.2 ± 0.4 | 80.9 ± 3.0 | 70.3 ± 2.0 | 69.7 / 73.3 |
| A: cross-encoder | equivariant | 70.6 ± 0.8 | 90.9 ± 1.2 | 76.4 ± 0.5 | 69.6 / 76.5 |
| **B: + pair training (submitted)** | independent | 70.1 ± 1.9 | 78.8 ± 1.5 | 69.4 ± 0.9 | 71.4 / 70.8 |
| **B: + pair training (submitted)** | equivariant | 72.0 ± 1.7 | 89.5 ± 0.5 | 76.1 ± 1.0 | **73.5 / 77.6** |
| C: B + consistency loss | independent | 66.6 ± 2.6 | 75.6 ± 3.2 | 64.9 ± 3.4 | 67.5 / 66.4 |
| C: B + consistency loss | equivariant | 67.5 ± 1.6 | 87.2 ± 0.7 | 71.2 ± 1.9 | 67.4 / 71.5 |
| D: C + lexical/WordNet fusion | independent | 62.7 ± 0.9 | 68.5 ± 0.7 | 58.2 ± 1.2 | 63.0 / 59.2 |
| D: C + lexical/WordNet fusion | equivariant | 63.6 ± 0.5 | 77.0 ± 1.0 | 62.8 ± 0.6 | 64.1 / 63.2 |

Selection: the submitted system (B, equivariant, 3-seed ensemble) has the highest **validation** W-F1 among the ensembles
(74.7 vs 74.4 for A-equivariant). The dev split was not used for selection. C and D are *negative* ablations;
see the paper (§6) for the diagnosis: C under-fits, and D over-predicts `NEGATIVE_OTHER` via feature shortcuts.

**Official test / leaderboard:** the test set is released only in the evaluation phase (10–31 Jan 2027).
The submitted run is the **B_pair 3-seed ensemble with equivariant decoding**; see §6 for the exact command.
The leaderboard score is recorded in `results/leaderboard.json` after the evaluation phase.

## 3. Repository layout

```
configs/              ablation configs A_plain, B_pair, C_pair_cons, D_full (JSON, override train.py defaults)
scripts/
  get_data.sh               clone official data+scorer at a pinned commit into ./official
  convert_spacy_roberta.py  export RoBERTa-base from spaCy en_core_web_trf into HF format (+ numerical check)
  setup_resources.sh        get_data + WordNet + model conversion (one-time)
  run_experiments.sh        train all configs x seeds (skips finished runs)
  reproduce_all.sh          EVERYTHING end-to-end (setup, tests, baselines, training, aggregation, figures)
  make_paper_tables.py      LaTeX tables/macros for the paper, generated from results JSON
  make_submission.sh        train final models (keeps checkpoints) and predict the official test file
src/dico/
  data.py          loading, label reversal map, grouped (pair-level) validation split
  evaluate.py      wrapper around the OFFICIAL scorer (official/evaluation_functions)
  baselines.py     majority, TF-IDF+LR, lexical/WordNet+LR
  features.py      directional lexical + WordNet features
  train.py         cross-encoder training (pair training, consistency loss, feature fusion)
  aggregate.py     official scores for all runs, seeds mean/std, seed ensembles
  error_analysis.py quantitative + qualitative error analysis
  figures.py       paper figures
  predict.py       predictions for any CSV (e.g. the official test file)
tests/test_core.py unit tests (reversal map, equivariance guarantee, grouped split)
results/          all outputs (scores, predictions, logs, figures, error analysis)
paper/            LaTeX source of the system description paper (ACL template)
```

## 4. Reproducing the results (step by step)

Tested on Ubuntu 24.04 (x86-64), Python **3.13.18**, CPU only (2 cores, 8 GB RAM). No GPU is required.
Total runtime is about **3 hours on 2 CPU cores**. Most of that is the 12 training runs, about 12–15 min each.
More cores make it faster. If a CUDA GPU is visible, PyTorch does not use it: the code runs on CPU unless modified.

### 4.0 Fastest route: Google Colab

Open `DiCo_NLI_Colab.ipynb` in Colab
(<https://colab.research.google.com/github/Youssefady/dico-nli-semeval2027/blob/main/DiCo_NLI_Colab.ipynb>).
Choose a T4 GPU runtime, then Runtime → Run all. On a GPU the submitted system (3 seeds) trains in a few minutes.
GPU runs are selected with `DICO_DEVICE=auto` (or `cuda`). The default is `cpu`, the setting that produced the paper's numbers.
GPU arithmetic differs slightly, so scores can move by about ±1 point.

### 4.0b VS Code / your own computer (Windows, macOS, Linux)

Requires Python 3.10–3.13 and Git. In VS Code: File → Open Folder → this project, then Terminal → New Terminal:

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        macOS/Linux:  source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-local.txt
python run_project.py setup      # once: data, scorer, WordNet, encoder
python run_project.py score      # official scores of the saved predictions (paper numbers)
python run_project.py demo       # live demo (trains one model first, ~15 min on CPU)
python run_project.py train      # submitted system, 3 seeds, then its official scores
```

You can also start every step from VS Code's Run and Debug panel (`.vscode/launch.json`).

### 4.1 Environment

**Option A: venv (recommended)**

```bash
git clone <THIS_REPO_URL> dico-nli && cd dico-nli
python3.13 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
# CPU-only PyTorch wheel first (avoids a multi-GB CUDA download):
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt          # includes the spaCy en_core_web_trf wheel (~460 MB, from GitHub)
```

**Option B: conda**

```bash
conda env create -f environment.yml && conda activate dico-nli
```

### 4.2 Data, lexical resources and encoder (one-time, ~3 min)

```bash
bash scripts/setup_resources.sh
```

This script:
* clones the official DiCo-NLI repository into `./official` at commit
  `2c3e909bfa263a583976d30e2f3fcfc43fedff20` (train/dev data, official scorer). We do **not** redistribute the data.
* downloads WordNet 3.0 via NLTK (`wordnet`, `omw-1.4`).
* converts the RoBERTa-base encoder from spaCy's `en_core_web_trf` 3.8.0 into a Hugging Face directory
  `models/spacy-roberta-base`. It verifies that the tokenizer ids equal spaCy's own and that the hidden states
  match (max abs diff ≈ 6e-6). It fails loudly otherwise.

> **Why this encoder?** It is version-pinned and installable from GitHub/PyPI only, so the results do not depend
> on Hugging Face Hub availability. These weights are RoBERTa-base further trained by Explosion on OntoNotes,
> so they are **not** byte-identical to `FacebookAI/roberta-base`. To try the vanilla Hub checkpoint instead, add
> `--model FacebookAI/roberta-base` to `dico.train`. That is a different experiment, and its numbers will differ from the paper.

### 4.3 Run everything

```bash
bash scripts/reproduce_all.sh 2>&1 | tee reproduce.log
```

Or run it step by step (all commands from the repo root, with `export PYTHONPATH=src`):

| Step | Command | Output | Time (2 cores) |
|---|---|---|---|
| Unit tests | `python -m pytest -q tests` | 4 passed | 5 s |
| Baselines | `python -m dico.baselines --out results/baselines` | `results/baselines/summary.json` | 10 s |
| Train all 12 runs | `bash scripts/run_experiments.sh` | `results/runs/<cfg>_s<seed>/` | ~3 h |
| One run only | `python -m dico.train --config configs/D_full.json --seed 13 --out results/runs/D_full_s13` | | ~13 min |
| Aggregate | `python -m dico.aggregate` | `results/summary.{json,md}`, `results/predictions/` | 1 min |
| Error analysis | `python -m dico.error_analysis` | `results/error_analysis/` | 10 s |
| Figures | `python -m dico.figures` | `results/figures/` | 5 s |
| Paper tables | `python scripts/make_paper_tables.py` | `paper/generated/` | 1 s |
| Paper PDF | `cd paper && latexmk -pdf main.tex` | `paper/main.pdf` | 30 s |

`run_experiments.sh` skips runs that already exist, so an interrupted job can be resumed. Choose subsets with
`SEEDS="13" bash scripts/run_experiments.sh D_full`.

### 4.4 Determinism and expected variance

Seeds are fixed (`random`, `numpy`, `torch`, `PYTHONHASHSEED=0`) and `torch.use_deterministic_algorithms` is on.
The internal validation split is fixed (`split_seed=13`, 15% of source pairs).
Re-running on the **same** hardware and library versions reproduces the per-seed scores. On different
CPUs or BLAS builds, floating-point reductions can differ, so individual seeds may move by about ±1 point.
The seed mean, the ensemble and the ablation ordering are stable. Baselines are fully deterministic.

### 4.5 Scoring any prediction file with the official scorer

```bash
PYTHONPATH=src python -m dico.evaluate --split dev --predictions results/predictions/B_pair_equivariant_ensemble_dev.csv
```

## 5. Ablations and design

| Config | Pair training | Consistency loss (λ=1) | Feature fusion |
|---|---|---|---|
| `A_plain` | – | – | – |
| `B_pair` | ✓ | – | – |
| `C_pair_cons` | ✓ | ✓ | – |
| `D_full` | ✓ | ✓ | ✓ |

The submitted system is `B_pair` + equivariant decoding. Every config is evaluated with both decoders (independent, equivariant). That makes 8 controlled system variants × 3 seeds.
Shared hyper-parameters (`src/dico/train.py: DEFAULTS`): AdamW, lr 3e-5 (encoder) / 1e-3 (head and feature MLP),
batch 16 units, 5 epochs, linear warm-up 10%, weight decay 0.01, max length 48, dropout 0.1, gradient clipping 1.0.
The best epoch is chosen on the internal validation split (W-F1). The official dev split is **never** used for training or selection.

## 6. Making the official test submission (evaluation phase, 10–31 Jan 2027)

1. Download the official Track 1 test input (CSV with `instance_id,text1,text2,...`) from CodaBench or the task repo.
2. Run:
   ```bash
   bash scripts/make_submission.sh path/to/test_track1_input.csv
   ```
   This trains `B_pair` for seeds 13/42/2027 (keeping checkpoints). It then writes `submission/predictions.csv`,
   validates the format, and zips it to `submission/submission.zip`.
3. Upload `submission/submission.zip` to the CodaBench competition 18038 (Track 1), under the registered team.
4. Copy the leaderboard scores into `results/leaderboard.json` (`{"weighted_f1":…, "soft_cons":…, "hard_cons":…, "rank":…}`),
   then rerun `python scripts/make_paper_tables.py`. The paper updates automatically.

## 7. External resources (cited and marked)

| Resource | Use | License / source |
|---|---|---|
| DiCo-NLI data, official scorer (`official/`) | training/eval data, metrics | GPL-3.0, task organizers (not redistributed) |
| RoBERTa-base (Liu et al., 2019) via spaCy `en_core_web_trf` 3.8.0 | pretrained encoder | MIT (spaCy model card), Explosion |
| WordNet 3.0 via NLTK | lexical features | WordNet license |
| PyTorch, Transformers, scikit-learn, spaCy, NLTK | libraries | respective licenses |

No external NLI training data, no LLM APIs and no test labels are used. Model metadata for the organizers:
open-weight encoder-only model, supervised fine-tuning, 3-seed ensembling, no retrieval, no external training data.

**Dataset artifact (not exploited).** In the released splits, `NEGATIVE_OTHER` items never have a reversed
counterpart, while every reversible item does. A system could therefore detect `NEGATIVE_OTHER` from the file
structure alone. Our system does not do this. Every prediction depends only on the instance's own two phrases.

## 8. Use of AI assistants (declaration)

Parts of the code, documentation and paper drafting were produced with the help of an AI assistant (Claude, Anthropic).
All experiments were executed, checked and are understood by the author, who takes full responsibility for the content.

## 9. Individual contribution

| Member | Owned parts |
|---|---|
| Youssef Fady | All parts: data pipeline and grouped validation split; baselines; RoBERTa cross-encoder; pair training; consistency regulariser; lexical/WordNet feature fusion; equivariant decoding; ablation experiments over 3 seeds; error analysis; test submission |

## 10. License

Code: MIT (see `LICENSE`). The official data and scorer remain under the organizers' GPL-3.0 license and are downloaded, not redistributed.
