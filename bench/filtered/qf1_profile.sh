#!/usr/bin/env bash
# Round QF1: cycles, instructions, and a call-graph profile of the server (PID in ~/run/ARM.pid) under 16 clients on one NB1 filter.
# Usage: qf1_profile.sh ARM PORT FILTER OUTDIR     (needs perf; clients on CPUs 6,7)
set -uo pipefail
arm=$1; port=$2; f=$3; out=$4; mkdir -p "$out"; export PATH=$HOME/.local/bin:$PATH NB1_CONSISTENCY=eventual
pid=$(cat "$HOME/run/$arm.pid"); cd "$HOME/src/bench/filtered"
taskset -c 6,7 uv run --group others python qf1_drive.py blowfish /mnt/nvme/nb1 --tag "prof-$arm-$f" --url "http://127.0.0.1:$port" \
  --filters "$f" --passes 1 --total 40000 --warm 3000 --out "$out/drive.jsonl" > "$out/drive-$f.log" 2>&1 &
d=$!
sleep 20   # recall pass and warmup
q0=$(curl -s "localhost:$port/metrics" | grep -c . )
perf stat -e cycles,instructions,task-clock -p "$pid" -o "$out/stat-$f.txt" -- sleep 8 &
perf record -F 997 -g --call-graph fp -p "$pid" -o "$out/perf-$f.data" -- sleep 8 > /dev/null 2>&1
wait $! 2>/dev/null; kill -0 $d 2>/dev/null && wait $d
cat "$out/stat-$f.txt" | grep -E "cycles|instructions|task-clock"
