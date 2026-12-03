#!/usr/bin/env bash
# Round F3: one tuning setting after another against one running server (a `tune` build, BF_TUNE_FILE set).
# Usage: f3_sweep.sh "FILTERS" "knob=v,knob=v" "knob=v" ...   (a setting is comma-separated name=value pairs; "" is the defaults)
# Writes each setting to the tuning file, waits a second for the server to re-read it, and measures every filter.
set -uo pipefail
cd "$(dirname "$0")"
TUNE=${BF_TUNE_FILE:-/mnt/nvme/run/tune.txt}; FILTERS=$1; shift
for setting in "$@"; do
  echo "$setting" | tr ',' '\n' > "$TUNE"; sleep 1
  for f in ${FILTERS//,/ }; do
    ./f3_measure.sh "f3-${setting:-default}" "$f" 2>&1 | python3 -c "
import sys, json
for l in sys.stdin:
    r = json.loads(l); print('$setting', r['filter'], 'recall', r['recall10'], 'p50', r['latency_ms']['p50'], 'p90', r['latency_ms']['p90'], 'qps', r['qps16'])"
  done
done
: > "$TUNE"
