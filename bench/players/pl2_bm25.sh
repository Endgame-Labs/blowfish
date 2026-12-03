#!/usr/bin/env bash
# Round PL2, row 3a: blowfish BM25 on 1M MS MARCO (PL1's harness). Strong (the default) and eventual, two passes each,
# on one server after one load. Results append to ~/results/pl2-bm25.jsonl.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; D=/mnt/nvme/data; OUT=$HOME/results/pl2-bm25.jsonl; mkdir -p "$HOME/results"
cd "$P"
BF_KEEP_CACHE=0 ./bf_serve.sh start 24 18100 bm25; export BM25_URL=http://127.0.0.1:18100
t=$(date +%s)
taskset -c 6,7 uv run --project $HOME/src/bench/nq --group others python -I bm25.py load blowfish $D/msmarco/corpus.jsonl 2>&1 | tail -2
echo "load $(( $(date +%s) - t )) s" >> "$HOME/results/pl2-bm25-load.txt"
./wait_idle.sh 18100 msmarco
./bf_serve.sh stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_KEEP_CACHE=1 ./bf_serve.sh start 24 18100 bm25
for c in strong eventual; do
  for pass in 1 2; do
    BM25_CONSISTENCY=$c taskset -c 6,7 uv run --project $HOME/src/bench/nq --group others python -I bm25.py measure blowfish --queries $D/queries.json \
      --mrr-queries $D/queries-mrr.json --truth $D/msmarco/truth.json --tag "pl2-bm25-$c-pass$pass" --out "$OUT" 2>&1 | tail -2 | cut -c1-400
  done
done
echo "{\"status\": $(curl -s localhost:18100/_blowfish/v1/status)}" >> $HOME/results/pl2-status.jsonl
./bf_serve.sh stop
