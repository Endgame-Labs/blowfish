#!/usr/bin/env bash
# Round PL2, row 2: NB1 filtered vector search on blowfish (the PL1 box). DATA is the prepared NB1 directory.
# Usage: pl2_nb1.sh load      load the 1M multilingual rows into namespace nb1 and wait until indexed and reclustered
#        pl2_nb1.sh measure   fresh server (defaults), heat with the six-filter mix until a graph is usable, then
#                             measure every filter plus unfiltered: eventual (two rounds) and strong (one round)
# Results append to ~/results/pl2-nb1.jsonl, the graph status to ~/results/pl2-status.jsonl.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; F="$HOME/src/bench/filtered"; D=${DATA:-/mnt/nvme/nb1}
OUT=$HOME/results/pl2-nb1.jsonl; ST=$HOME/results/pl2-status.jsonl; mkdir -p "$HOME/results"
cd "$F"
case $1 in
load)
  BF_KEEP_CACHE=0 "$P/bf_serve.sh" start 24 18100 nb1
  taskset -c 6,7 uv run python load.py blowfish $D --url http://127.0.0.1:18100 --namespace nb1 2>&1 | tail -2
  "$P/wait_idle.sh" 18100 nb1
  "$P/bf_serve.sh" stop;;
measure)
  "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  BF_KEEP_CACHE=1 "$P/bf_serve.sh" start 24 18100 nb1
  taskset -c 6,7 uv run python heat.py $D --url http://127.0.0.1:18100 --namespace nb1 --filter mix --clients 4 --minutes 40 | tee ~/logs/pl2-heat-nb1.log | tail -2 | cut -c1-300
  echo "{\"tag\": \"pl2-nb1-after-heat\", \"status\": $(curl -s localhost:18100/_blowfish/v1/status)}" >> "$ST"
  ALL=len50,lang_de,bucket_lt50,bucket_lt10,bucket_eq7,de_bucket_lt50,all
  for r in 1 2; do
    NB1_CONSISTENCY=eventual taskset -c 6,7 uv run python measure.py blowfish $D --tag pl2-nb1-eventual-r$r --url http://127.0.0.1:18100 \
      --namespace nb1 --cpus 6,7 --mode full --filters $ALL --out $OUT 2>&1 | tail -1 | cut -c1-200
  done
  taskset -c 6,7 uv run python measure.py blowfish $D --tag pl2-nb1-strong-r1 --url http://127.0.0.1:18100 \
    --namespace nb1 --cpus 6,7 --mode full --filters $ALL --out $OUT 2>&1 | tail -1 | cut -c1-200
  echo "{\"tag\": \"pl2-nb1-end\", \"status\": $(curl -s localhost:18100/_blowfish/v1/status)}" >> "$ST"
  "$P/bf_serve.sh" stop;;
esac
