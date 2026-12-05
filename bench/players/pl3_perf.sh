#!/usr/bin/env bash
# Round PL3: a short perf profile of blowfish serving NQ BM25 or hybrid at 16 clients (eventual), on the PL1 box.
# Usage: pl3_perf.sh SHAPE   (bm25 | hybrid)   after `pl3_hybrid.sh load`. Writes ~/results/pl3-perf-SHAPE.txt (top symbols).
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; H="$HOME/src/bench/hybrid"; D=/mnt/nvme/data; shape=$1
"$P/bf_serve.sh" stop; sleep 2
BF_KEEP_CACHE=0 "$P/bf_serve.sh" start 24 18100 hybrid
PID=$(pgrep -x blowfish | head -1)
cd "$H"
HYB_CONSISTENCY=eventual taskset -c 6,7 uv run --group others python measure.py $D --engine blowfish --url http://127.0.0.1:18100 --ns nq \
  --tag "pl3-perf-$shape" --shapes $shape --no-leg100 --no-hydrate --out /dev/null > ~/logs/pl3-perf-$shape-measure.log 2>&1 &
M=$!
# the quality pass (3,452 queries, four threads) and the warm-up come first; sample the CPU of the whole query path for 25 s
sleep ${PERF_DELAY:-40}
sudo perf record -F 499 -g -p $PID -o ~/results/pl3-perf-$shape.data -- sleep 25 >/dev/null 2>&1
sudo perf report -i ~/results/pl3-perf-$shape.data --no-children --percent-limit 1.2 --stdio -g none 2>/dev/null | grep -v '^#' | grep -v '^$' | head -40 > ~/results/pl3-perf-$shape.txt
wait $M
"$P/bf_serve.sh" stop
