#!/usr/bin/env bash
# Round SF2, second pass: the candidate was rebuilt with filtered and projected queries on the CPU workers (counted in flight, as the
# general path runs them). Build it, start both arms, heat them together, measure NB1, run the same-graph check, and stop.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; R=$HOME/results; mkdir -p "$R"
stage() { echo "STAGE $1 $(date -u +%H:%M:%S)"; }
stage build;       bash "$P/sf2_box.sh" build cand "$HOME/src"
stage nb1-heat;    "$P/sf2_heat.sh" nb1
stage nb1-measure; "$P/sf2_measure.sh" nb1
stage nb1-same;    ( cd "$HOME/src/bench/filtered" && uv run --group others python "$P/sf2_same_graph.py" nb1 /mnt/nvme/nb1 --url http://127.0.0.1:18102 --n 200 ) | tee "$R/sf2-same-nb1-r2.txt"
for arm in base cand; do curl -s localhost:$([ $arm = base ] && echo 18101 || echo 18102)/metrics | grep -E "^blowfish_typed_queries_total" | sed "s/^/$arm /"; done
for arm in base cand; do "$P/sf2_serve.sh" stop $arm; done
stage done
