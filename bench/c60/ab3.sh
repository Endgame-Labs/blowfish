#!/bin/bash
# Round C59 paired driver (benchmark host; needs B and R in the environment, measure.py and ann-strong.json in ~/out).
# Usage: ab3.sh CLIENTS RUNS PAIRS TAG=BIN[:ENV=V,...] ...   Interleaves the named arms, PAIRS times each, production cache settings.
cd ~/out
ROFF=${ROFF:-0}; clients=$1; runs=$2; pairs=$3; shift 3
P="--block-size 262144 --coalesce 32"
for r in $(seq $((ROFF+1)) $((ROFF+pairs))); do
  for arm in "$@"; do
    tag=${arm%%=*}; rest=${arm#*=}; bin=${rest%%:*}; envs=""
    if [[ "$rest" == *:* ]]; then for kv in $(echo "${rest#*:}" | tr , ' '); do envs="$envs --env $kv"; done; fi
    python3 measure.py --binary ~/bin/$bin --url "s3://$B/tmp/c5/10m" --region "$R" --namespace wikipedia-10m \
      --workload ann-strong.json --arm conc --runs "$runs" --clients "$clients" --work ~/work-m \
      --out ~/out/$tag-r$r-c$clients.json $P $envs > ~/out/$tag-r$r-c$clients.log 2>&1
  done
done
