#!/usr/bin/env bash
# Round PL3, row 1: blowfish's warm NQ rows on the PL1 box, after the namespace `nq` is loaded and reclustered
# (prefix $PL_PREFIX/nq; see bf_serve.sh). Results append to ~/results/pl3-nq.jsonl; the graph status is saved
# next to each measurement in ~/results/pl3-status.jsonl.
# Usage: pl3_nq.sh ivf      the IVF path (no graph yet): 48 and 96 probes, eventual and strong, on a fresh server each
#        pl3_nq.sh graph [NPROBE=48]   one server: heat until a graph is usable, then measure eventual and strong. The graph's
#                           ef is calibrated against the IVF path at this probe count, so NPROBE sets the recall the graph matches
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; F="$HOME/src/bench/filtered"; D=/mnt/nvme/data
OUT=$HOME/results/pl3-nq.jsonl; ST=$HOME/results/pl3-status.jsonl; mkdir -p "$HOME/results"
export NQ_QUALITY_K=10 NQ_ENGINE=blowfish
status() { # tag: save the graph state beside a measurement
  echo "{\"tag\": \"$1\", \"status\": $(curl -s localhost:18100/_blowfish/v1/status)}" >> "$ST"
  curl -s localhost:18100/_blowfish/v1/status | python3 -c 'import json,sys; d=json.load(sys.stdin)["hot_graphs"].get("nq",{}); print("graphs:", [{"usable": (g.get("calibration") or {}).get("usable"), "ef": (g.get("calibration") or {}).get("ef"), "building": g.get("building")} for g in d.get("graphs",[])], "answered:", d.get("answered"))'
}
measure() { # tag consistency
  ( cd "$N" && NQ_CONSISTENCY=$2 taskset -c 6,7 uv run python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace nq \
      --tag "$1" --cpus 6,7 --out "$OUT" 2>&1 | tail -1 )
}
case $1 in
ivf)
  for np in 48 96; do
    "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
    BF_KEEP_CACHE=1 BF_ENV="BLOWFISH_ANN_NPROBE=$np" "$P/bf_serve.sh" start 24 18100 hybrid
    for c in eventual strong; do
      measure "pl3-ivf-$np-$c" $c; status "pl3-ivf-$np-$c"
    done
  done
  "$P/bf_serve.sh" stop;;
graph)
  "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  np=${2:-48}
  BF_KEEP_CACHE=1 BF_ENV="BLOWFISH_ANN_NPROBE=$np" "$P/bf_serve.sh" start 24 18100 hybrid
  ( cd "$F" && taskset -c 6,7 uv run python heat.py $D --url http://127.0.0.1:18100 --namespace nq --filter none --clients 4 --minutes 40 ) | tee -a ~/logs/pl3-heat.log | tail -3
  status "pl3-graph-$np-after-heat"
  for c in eventual strong; do
    measure "pl3-graph-$np-$c" $c; status "pl3-graph-$np-$c"
  done;;
esac
