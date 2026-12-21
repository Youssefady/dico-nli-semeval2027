#!/usr/bin/env bash
# One-time resources: official data (pinned commit), WordNet, converted RoBERTa encoder.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/get_data.sh
python - <<'PY'
import os, nltk
os.environ.setdefault("NLTK_ALLOW_PROXIED_URLOPEN", "1")  # only matters behind an HTTP proxy
for pkg in ("wordnet", "omw-1.4"):
    assert nltk.download(pkg, quiet=True), f"failed to download {pkg}"
print("[setup] WordNet ready")
PY
if [ ! -f models/spacy-roberta-base/model.safetensors ]; then
  python scripts/convert_spacy_roberta.py --out models/spacy-roberta-base
fi
echo "[setup] done"
