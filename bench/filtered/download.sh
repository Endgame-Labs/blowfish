#!/usr/bin/env bash
# Download the Cohere multilingual wikipedia shards NB1 needs into DATA_DIR/raw/<lang>/.
# Shards 0000 and 0001 (100,000 rows each) make the 200,000-row corpus per language; 0002 supplies held-out queries.
# Usage: download.sh DATA_DIR   (about 5.5 GB; public on the Hugging Face Hub)
set -euo pipefail
cd "$1"
B="${HF_ENDPOINT:-https://huggingface.co}/datasets/CohereLabs/wikipedia-2023-11-embed-multilingual-v3/resolve/main"
for l in en de fr es ru; do
  mkdir -p "raw/$l"
  for s in 0000 0001 0002; do
    [ -s "raw/$l/$s.parquet" ] || curl -sSL --retry 5 -C - -o "raw/$l/$s.parquet" "$B/$l/$s.parquet"
  done
done
