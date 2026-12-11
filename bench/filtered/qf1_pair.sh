#!/usr/bin/env bash
# Round QF1: paired passes. Both arms are running (base on 18101, cand on 18102) and heated. For each filter, REPS rounds of
# base then cand (a pass is 24,000 requests at 16 clients after a 3,000-request warmup), so drift hits both arms.
# Usage: qf1_pair.sh TAG "f1,f2,..." [REPS=3] [OUT=~/results/qf1.jsonl]
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH NB1_CONSISTENCY=eventual
tag=$1; filters=$2; reps=${3:-3}; out=${4:-$HOME/results/qf1.jsonl}
cd "$HOME/src/bench/filtered"
declare -A PORT=([base]=18101 [cand]=18102)
for f in ${filters//,/ }; do
  for r in $(seq 1 "$reps"); do
    for arm in base cand; do
      taskset -c 6,7 uv run --group others python qf1_drive.py blowfish /mnt/nvme/nb1 --tag "$tag-$arm-r$r" --url "http://127.0.0.1:${PORT[$arm]}" \
        --filters "$f" --passes 1 --total 24000 --warm 3000 --out "$out" | cut -c1-230
    done
  done
done
echo PAIR-DONE
