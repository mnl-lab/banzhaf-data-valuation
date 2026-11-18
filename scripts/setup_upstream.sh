#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DEST="$ROOT/third_party/knn-banzhaf-code"
REV="4adce8167e80c2e0bbb624c90fa52012f8544ac3"
mkdir -p "$ROOT/third_party"
if [ ! -d "$DEST/.git" ]; then
    git clone https://github.com/Guangyi-Zhang/knn-banzhaf-code.git "$DEST"
fi
git -C "$DEST" fetch --quiet origin "$REV"
git -C "$DEST" checkout --quiet --detach "$REV"
echo "Pinned upstream to $(git -C "$DEST" rev-parse --short HEAD)"
