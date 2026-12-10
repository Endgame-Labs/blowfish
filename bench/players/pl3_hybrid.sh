#!/usr/bin/env bash
# Round PL3, row 3b: blowfish on NB2's hybrid benchmark (bench/hybrid, BEIR NQ with text). Load once, then measure
# strong (the default) and eventual on one fresh server. Results append to ~/results/pl3-hybrid.jsonl.
# Usage: pl3_hybrid.sh load | measure
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; H="$HOME/src/bench/hybrid"; D=${D:-/mnt/nvme/data}; OUT=$HOME/results/pl3-hybrid${REP:+-$REP}.jsonl; mkdir -p "$HOME/results"
cd "$H"
case $1 in
load)
  BF_KEEP_CACHE=0 "$P/bf_serve.sh" start 24 18100 hybrid
  t=$(date +%s); taskset -c 6,7 uv run --group others python load.py $D --url http://127.0.0.1:18100 --ns nq 2>&1 | tail -2
  echo "hybrid load $(( $(date +%s) - t )) s" >> "$HOME/results/pl3-bm25-load.txt"
  "$P/wait_idle.sh" 18100 nq; "$P/bf_serve.sh" stop;;
measure)
  "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  BF_KEEP_CACHE=1 "$P/bf_serve.sh" start 24 18100 hybrid
  for c in strong eventual; do
    HYB_CONSISTENCY=$c taskset -c 6,7 uv run --group others python measure.py $D --engine blowfish --url http://127.0.0.1:18100 --ns nq \
      --tag "pl3-hybrid-$c" --rss-cgroup /sys/fs/cgroup/system.slice/pl-blowfish.scope --out $OUT 2>&1 | tail -3 | cut -c1-300
    echo "{\"tag\": \"pl3-hybrid-$c\", \"status\": $(curl -s localhost:18100/_blowfish/v1/status)}" >> $HOME/results/pl3-status.jsonl
  done
  "$P/bf_serve.sh" stop;;
esac
