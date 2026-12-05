#!/usr/bin/env bash
# Round GH1: one arm's NQ heat test on the PL box. Starts the arm's server fresh (cold page cache, default settings,
# BLOWFISH_ANN_NPROBE=48, 6 cores, 24 GiB) on its own copy of the NQ store, heats it with heat.py on the other two cores until
# a graph is usable, saves the log and the graph status, and stops the server. Usage: gh1_heat.sh base|cand
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; F="$HOME/src/bench/filtered"; arm=$1; D=/mnt/nvme/data
"$P/gh1_serve.sh" stop "$arm"; sleep 2
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
"$P/gh1_serve.sh" start "$arm" 18100 store 24
( cd "$F" && taskset -c 6,7 uv run python heat.py $D --url http://127.0.0.1:18100 --namespace nq --filter none --clients 4 --minutes 30 > "$HOME/logs/heat-$arm.log" 2>&1 )
curl -s localhost:18100/_blowfish/v1/status > "$HOME/logs/status-$arm.json"
"$P/gh1_serve.sh" stop "$arm"
tail -n 1 "$HOME/logs/heat-$arm.log" | cut -c1-300
