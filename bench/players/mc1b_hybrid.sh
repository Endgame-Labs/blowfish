#!/usr/bin/env bash
# MC1b: BM25 and hybrid (BM25 plus vector, RRF) under a memory cap, to check the compiled tier's view pool does not
# starve the text readers. Usage: mc1b_hybrid.sh LABEL MEM_GIB   (BF_BIN picks the binary; reads ~/.pl_env like mc1_run.sh)
# Writes ~/results/mc1b/LABEL/ and appends to ~/results/mc1b/hybrid.jsonl. The store is the NB2 one (title, text, vector).
set -uo pipefail
source ~/.pl_env; export PATH=$HOME/.local/bin:$PATH
label=$1; mem=$2
P="$HOME/src/bench/players"; H="$HOME/src/bench/hybrid"; D=/mnt/nvme/data
O=$HOME/results/mc1b/$label; mkdir -p "$O"
"$P/bf_serve.sh" stop; sleep 35; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_KEEP_CACHE=0 "$P/bf_serve.sh" start "$mem" 18100 store </dev/null >"$O/start.out" 2>&1 || { echo start failed; exit 1; }
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
( cd "$H" && taskset -c 6,7 uv run python measure.py $D --engine blowfish --url http://127.0.0.1:18100 --ns nq --tag "$label" \
    --shapes bm25,hybrid --no-leg100 --lat-n 400 --qps-n 1000 --no-hydrate --rss-cgroup $CG --out "$HOME/results/mc1b/hybrid.jsonl" 2>&1 | tail -3 ) | tee "$O/measure.txt"
{ echo "== cgroup"; cat $CG/memory.current $CG/memory.peak 2>/dev/null; grep -E '^(anon|file) ' $CG/memory.stat; echo "== events"; cat $CG/memory.events; } > "$O/mem-end.txt"
curl -s localhost:18100/metrics | grep -E '^blowfish_' | grep -v quantile > "$O/metrics-end.txt"
echo "peak=$(systemctl show pl-blowfish.scope -p MemoryPeak --value | awk '{printf "%d MiB", $1/1048576}')" | tee "$O/peak.txt"
"$P/bf_serve.sh" stop
