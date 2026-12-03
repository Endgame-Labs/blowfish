#!/usr/bin/env bash
# MS MARCO 1M BM25 for each engine: start, load, measure, stop. Results append to ~/results/bm25.jsonl.
# Usage: run_bm25.sh ENGINE...   (blowfish opensearch paradedb lancedb qdrant)
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; D=/mnt/nvme/data; OUT=$HOME/results/bm25.jsonl; mkdir -p "$HOME/results" "$HOME/logs"
cd "$P"
for e in "$@"; do
  echo "== $e $(date -u +%T)"
  case $e in
  blowfish) ./bf_serve.sh start 24 18100 blowfish-bm25; export BM25_URL=http://127.0.0.1:18100;;
  opensearch) ./engines.sh start opensearch 24; export BM25_URL=http://127.0.0.1:18120;;
  qdrant) ./engines.sh start qdrant 24; export BM25_URL=http://127.0.0.1:18110;;
  paradedb) ./engines.sh start paradedb 24; export BM25_DSN=postgresql://postgres:pw@127.0.0.1:18130/postgres;;
  lancedb) export BM25_DB=/mnt/nvme/run/lance-bm25;;
  esac
  run() { if [ $e = lancedb ]; then ./capped.sh 24 0-5 "$@"; else taskset -c 6,7 "$@"; fi; }
  s=$(date +%s)
  run uv run --project $HOME/src/bench/nq --group others python -I bm25.py load $e $D/msmarco/corpus.jsonl 2>&1 | tail -3
  echo "load $e $(( $(date +%s) - s )) s" >> "$HOME/results/bm25-load.txt"
  if [ $e = blowfish ]; then   # wait for indexing to settle
    until curl -s localhost:18100/v1/namespaces/msmarco/metadata | grep -q '"status":"up-to-date"'; do sleep 5; done; sleep 20
  fi
  sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  for pass in 1 2; do
    run uv run --project $HOME/src/bench/nq --group others python -I bm25.py measure $e --queries $D/queries.json --mrr-queries $D/queries-mrr.json \
      --truth $D/msmarco/truth.json --tag "$e-pass$pass" --out "$OUT" 2>&1 | tail -2
  done
  case $e in blowfish) ./bf_serve.sh stop;; lancedb) ;; *) ./engines.sh stop $e;; esac
done
