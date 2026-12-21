#!/usr/bin/env bash
# Final submission: B_pair x 3 seeds (checkpoints kept) -> ensemble + equivariant decoding on the test input.
# Usage: bash scripts/make_submission.sh path/to/test_track1_input.csv
set -euo pipefail
cd "$(dirname "$0")/.."
INPUT="${1:?give the official test input CSV}"
export PYTHONPATH=src PYTHONHASHSEED=0 NLTK_ALLOW_PROXIED_URLOPEN=1
RUNS=()
for s in 13 42 2027; do
  out="results/final/B_pair_s${s}"
  if [ ! -f "$out/best.pt" ]; then
    DICO_KEEP_CKPT=1 python -W ignore -m dico.train --config configs/B_pair.json --seed "$s" --out "$out"
  fi
  RUNS+=("$out")
done
mkdir -p submission
python -m dico.predict --runs "${RUNS[@]}" --input "$INPUT" --output submission/predictions.csv
python - "$INPUT" <<'PY'
import sys, pandas as pd
inp = pd.read_csv(sys.argv[1], keep_default_na=False); sub = pd.read_csv("submission/predictions.csv")
assert list(sub.columns) == ["instance_id", "label"], sub.columns
assert len(sub) == len(inp) and set(sub.instance_id) == set(inp.instance_id) and sub.instance_id.is_unique
assert set(sub.label) <= {"EQUIVALENCE", "FORWARD_ENTAILMENT", "BACKWARD_ENTAILMENT", "NEGATIVE_OTHER"}
print("[submission] format OK:", len(sub), "rows;", sub.label.value_counts().to_dict())
PY
(cd submission && rm -f submission.zip && python -c "import zipfile; z=zipfile.ZipFile('submission.zip','w'); z.write('predictions.csv'); z.close()")
echo "[submission] upload submission/submission.zip to CodaBench (competition 18038, Track 1)"
