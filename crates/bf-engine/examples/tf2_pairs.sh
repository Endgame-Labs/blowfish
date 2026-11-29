#!/bin/bash
# Round TF2: paired cold runs of the v0.1.92 baseline (on a copy with format 7 and 8 text) and the
# format-9 candidate (on a copy converted to format 9) for token filters. Cases: 1 token, 3 tokens,
# ContainsAnyToken (3 tokens), and a token that matches nothing.
# usage: tf2_pairs.sh BASE_CONFIG CAND_CONFIG BASE_BIN CAND_BIN PAIRS LABEL_PREFIX [CASES]
# Run from the repo root on the measurement host; each config names a private copy of the same namespace.
set -u
export PATH=$HOME/.local/bin:$PATH
BC=$1 CC=$2 BASE=$3 CAND=$4 PAIRS=$5 PREFIX=$6 CASES=${7:-"t1 t3 any none"}
mkdir -p .scratch/runs
ARMS="{\"base\":{\"BINARY\":\"$BASE\",\"CONFIG\":\"$BC\"},\"cand\":{\"BINARY\":\"$CAND\",\"CONFIG\":\"$CC\"}}"
run() { # label, filter
  uv run crates/bf-engine/examples/cold_ab.py --config "$BC" --binary "$BASE" --arms "$ARMS" \
    --scratch .scratch/runs --label "$PREFIX-$1" --queries "$PAIRS" --block-size 262144 \
    --coalesce-blocks 32 --s3-only-arm base --s3-only-arm cand --filters "$2" \
    > ".scratch/runs/$PREFIX-$1.out" 2>&1
  echo "done $1"
}
for c in $CASES; do
  case $c in
    t1) run t1 '["text","ContainsAllTokens","american"]' ;;
    t3) run t3 '["text","ContainsAllTokens","american football league"]' ;;
    any) run any '["text","ContainsAnyToken","american football league"]' ;;
    none) run none '["text","ContainsAllTokens","zzqxjvkw"]' ;;
  esac
done
