#!/usr/bin/env bash
# Round SF1 control: on ONE server (so one graph), the answer digest of the typed path against the general path, which a
# `distance_metric` field forces. Usage: sf1_same_graph.sh BINARY   (digests append to ~/results/sf1-same-graph.txt)
set -uo pipefail
source ~/.pl_env
BIN=$1; P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; F="$HOME/src/bench/filtered"; D=/mnt/nvme/data
"$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_BIN=$BIN BF_KEEP_CACHE=1 BF_ENV="BLOWFISH_ANN_NPROBE=48" "$P/bf_serve.sh" start 24 18100 store
( cd "$F" && taskset -c 6,7 uv run python heat.py $D --url http://127.0.0.1:18100 --namespace nq --filter none --clients 4 --minutes 30 ) | tail -1
for round in 1 2; do for c in eventual strong; do for g in "" --general; do for inc in id empty; do
  ( cd "$N" && taskset -c 6,7 uv run python -I "$P/sf1_digest.py" $D --consistency $c --include $inc $g ) | sed "s/^/$inc /" | tee -a "$HOME/results/sf1-same-graph.txt"
done; done; done; done
curl -s localhost:18100/metrics | grep -E "^blowfish_query_cpu_dispatch_total" | tee -a "$HOME/results/sf1-same-graph.txt"
"$P/bf_serve.sh" stop
echo SAME-DONE
