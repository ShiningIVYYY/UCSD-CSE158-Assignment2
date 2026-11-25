#!/usr/bin/env bash
# Download the Steam datasets into data/ (run from the repo root).
set -euo pipefail
mkdir -p data
cd data
BASE=https://mcauleylab.ucsd.edu/public_datasets/data/steam
for f in australian_users_items.json.gz australian_user_reviews.json.gz bundle_data.json.gz; do
  [ -f "$f" ] || curl -fL -O "$BASE/$f"
done
[ -f steam_games.json.gz ] || curl -fL -O https://cseweb.ucsd.edu/~wckang/steam_games.json.gz
# Optional (1.3 GB, only for the sequential stretch model):
# curl -fL -O https://cseweb.ucsd.edu/~wckang/steam_reviews.json.gz
ls -lh
