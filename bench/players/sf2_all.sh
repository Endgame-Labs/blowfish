#!/usr/bin/env bash
# Round SF2: the whole run on the box, after both binaries are built and the NQ and NB1 stores exist for both arms.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; R=$HOME/results; mkdir -p "$R"
stage() { echo "STAGE $1 $(date -u +%H:%M:%S)"; }
stage nb1-copy; aws s3 sync --only-show-errors --copy-props none s3://$PL_BUCKET/tmp/sf2/base/nb1 s3://$PL_BUCKET/tmp/sf2/cand/nb1
stage nq-heat;     "$P/sf2_heat.sh" nq
stage nq-measure;  "$P/sf2_measure.sh" nq
stage nq-same;     ( cd "$HOME/src/bench/players" && uv run --project "$HOME/src/bench/nq" python -I sf2_same_graph.py nq /mnt/nvme/data --url http://127.0.0.1:18102 --n 200 ) | tee "$R/sf2-same-nq.txt"
for arm in base cand; do curl -s localhost:$([ $arm = base ] && echo 18101 || echo 18102)/metrics | grep -E "^blowfish_typed_queries_total" | sed "s/^/$arm /"; done
stage nb1-heat;    "$P/sf2_heat.sh" nb1
stage nb1-measure; "$P/sf2_measure.sh" nb1
stage nb1-same;    ( cd "$HOME/src/bench/filtered" && uv run --group others python "$P/sf2_same_graph.py" nb1 /mnt/nvme/nb1 --url http://127.0.0.1:18102 --n 200 ) | tee "$R/sf2-same-nb1.txt"
for arm in base cand; do curl -s localhost:$([ $arm = base ] && echo 18101 || echo 18102)/metrics | grep -E "^blowfish_typed_queries_total" | sed "s/^/$arm /"; done
for arm in base cand; do "$P/sf2_serve.sh" stop $arm; done
stage done
