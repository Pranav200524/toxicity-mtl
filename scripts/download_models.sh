#!/usr/bin/env bash
# Download trained models + processed data (no training needed). Run from the repo root.
set -euo pipefail
REPO="Pranav200524/toxicity-mtl"; TAG="v1.0"; ZIP="toxscreen-models.zip"
if command -v gh >/dev/null 2>&1 && gh auth status >/dev/null 2>&1; then
  gh release download "$TAG" --repo "$REPO" --pattern "$ZIP" --clobber        # works for private repos you can access
else
  curl -L -o "$ZIP" "https://github.com/$REPO/releases/download/$TAG/$ZIP"    # public repos only
fi
unzip -qo "$ZIP" && rm "$ZIP" && echo "Done: models/ens and data/processed are ready. Start the app with: python server.py"
