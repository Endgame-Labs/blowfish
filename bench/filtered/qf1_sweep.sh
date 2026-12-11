#!/usr/bin/env bash
# Round QF1 tuning: the candidate server reads /tmp/qf1.knobs per query. For each knob setting, one recall pass and one 12,000-request pass at 16 clients.
# Usage: qf1_sweep.sh FILTER "KNOBS1" "KNOBS2" ...   (each KNOBS a comma list such as BF_QF1_AW=300,BF_QF1_KEEP=1000)
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH NB1_CONSISTENCY=eventual
f=$1; shift; cd "$HOME/src/bench/filtered"
for k in "$@"; do
  echo "$k" | tr ',' '\n' > /tmp/qf1.knobs; sleep 1
  taskset -c 6,7 uv run --group others python qf1_drive.py blowfish /mnt/nvme/nb1 --tag "sweep-$k" --url http://127.0.0.1:18102 \
    --filters "$f" --passes 1 --total 12000 --warm 2000 --out "$HOME/results/qf1-sweep.jsonl" | cut -c1-230
done
