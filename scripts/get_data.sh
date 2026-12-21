#!/usr/bin/env bash
# Downloads the official SemEval-2027 Task 2 (DiCo-NLI) data, scorer and starter kit
# into ./official at a pinned commit, so every run uses identical data.
set -euo pipefail
REPO_URL="https://github.com/ilopezgazpio/SemEval-2027-Task-X-DiCo-NLI.git"
COMMIT="${DICO_COMMIT:-2c3e909bfa263a583976d30e2f3fcfc43fedff20}"
DEST="$(cd "$(dirname "$0")/.." && pwd)/official"
if [ -d "$DEST/.git" ]; then
  echo "[get_data] $DEST already exists; checking out $COMMIT"
else
  git clone --filter=blob:none "$REPO_URL" "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$COMMIT" || true
git -C "$DEST" checkout --quiet "$COMMIT"
echo "[get_data] official data at commit $(git -C "$DEST" rev-parse HEAD)"
ls "$DEST/final_data/train" "$DEST/final_data/dev" | head -40
