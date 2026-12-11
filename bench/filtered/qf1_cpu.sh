#!/usr/bin/env bash
# Round QF1: server cycles, instructions, and CPU per query for one arm on one filter. perf stat covers the whole client run
# (a recall pass of 500 queries before and after, TOTAL timed requests, a warmup of WARM, and one request per client), so the
# queries counted are 1000 + TOTAL + WARM + 16. Usage: qf1_cpu.sh ARM PORT FILTER [TOTAL=24000] [OUT=~/results/qf1-cpu.jsonl]
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH NB1_CONSISTENCY=eventual
arm=$1; port=$2; f=$3; total=${4:-24000}; out=${5:-$HOME/results/qf1-cpu.jsonl}; warm=3000
pid=$(cat "$HOME/run/$arm.pid"); cd "$HOME/src/bench/filtered"; tmp=$(mktemp)
perf stat -x, -e cycles,instructions,task-clock -p "$pid" -o "$tmp" -- \
  taskset -c 6,7 uv run --group others python qf1_drive.py blowfish /mnt/nvme/nb1 --tag "cpu-$arm" --url "http://127.0.0.1:$port" \
  --filters "$f" --passes 1 --total "$total" --warm "$warm" --out /dev/null > /dev/null 2>&1
python3 - "$tmp" "$arm" "$f" "$((1000 + total + warm + 16))" "$out" <<'PY'
import json, sys
rows = {l.split(",")[2]: float(l.split(",")[0]) for l in open(sys.argv[1]) if l and not l.startswith("#") and l.split(",")[0].replace(".", "").isdigit()}
n = int(sys.argv[4])
rec = {"arm": sys.argv[2], "filter": sys.argv[3], "queries": n, "m_cycles_per_query": round(rows["cycles"] / n / 1e6, 3),
       "m_instructions_per_query": round(rows["instructions"] / n / 1e6, 3), "cpu_ms_per_query": round(rows["task-clock"] / n, 3)}
print(json.dumps(rec)); open(sys.argv[5], "a").write(json.dumps(rec) + "\n")
PY
rm -f "$tmp"
