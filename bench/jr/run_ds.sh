#!/bin/bash
# JR4 per-benchmark driver: run_ds.sh <dataset> "<E5 task>" <has_dev 0|1>
# dev opponent selection (100 queries, 4 rerankers), then Jev collection and the opponent on the test split. Config B only.
set -e
cd "$(dirname "$0")"; source ../../.scratch/jr4/env.sh
ds=$1; task=$2; dev=$3
ALL="cohere/rerank-v3.5 voyage/rerank-3 voyage/rerank-3-lite zeroentropy/zerank-2"
if [ "$dev" = 1 ]; then
  uv run python jr.py rerank-tpuf $ds --split dev --first-stage bm25 --models $ALL --limit 100 --depth 50 --task "$task" --concurrency 8
  uv run python choose.py $ds
fi
opp=$(uv run python -c "import json,common as C;print(json.load(open(C.WORK/'opponents.json')).get('$ds','voyage/rerank-3'))" 2>/dev/null || echo voyage/rerank-3)
echo "opponent $opp"
uv run python jr3.py collect $ds --split test --qset s1 --depth 50 --task "$task" --tag inst --concurrency 16 &
uv run python jr.py rerank-tpuf $ds --split test --first-stage bm25 --models $opp --depth 50 --task "$task" --concurrency 8
wait
