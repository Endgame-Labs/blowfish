#!/usr/bin/env bash
# Round SF2: after both NB1 servers are up and heating (sf2_heat.sh did the first half): wait until each graph is usable, measure,
# run the same-graph identity check on the candidate, print the typed counters, and stop the servers.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; R=$HOME/results; mkdir -p "$R"
stage() { echo "STAGE $1 $(date -u +%H:%M:%S)"; }
usable() { curl -s localhost:$1/_blowfish/v1/status | python3 -c 'import json,sys; d=json.load(sys.stdin)["hot_graphs"].get("nb1",{}); sys.exit(0 if any((g.get("calibration") or {}).get("usable") for g in d.get("graphs",[])) else 1)'; }
stage wait; until usable 18101 && usable 18102; do sleep 10; done; sleep 45
stage nb1-measure; "$P/sf2_measure.sh" nb1
stage nb1-same;    ( cd "$HOME/src/bench/filtered" && uv run --group others python "$P/sf2_same_graph.py" nb1 /mnt/nvme/nb1 --url http://127.0.0.1:18102 --n 200 ) | tee "$R/sf2-same-nb1.txt"
for arm in base cand; do curl -s localhost:$([ $arm = base ] && echo 18101 || echo 18102)/metrics | grep -E "^blowfish_typed_queries_total" | sed "s/^/$arm /"; done
for arm in base cand; do "$P/sf2_serve.sh" stop $arm; done
stage done
