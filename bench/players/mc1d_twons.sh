#!/usr/bin/env bash
# MC1d: two namespaces (nq and nq2, the same attribute) queried at once at MEM_GIB; both tiers should stay resident.
# Usage: mc1d_twons.sh LABEL MEM_GIB
set -uo pipefail
source ~/.pl_env; export PATH=$HOME/.local/bin:$PATH
label=$1; mem=$2
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; D=/mnt/nvme/data
O=$HOME/results/mc1d/$label; mkdir -p "$O"
export NQ_QUALITY_K=10 BLOWFISH_ANN_NPROBE=${BLOWFISH_ANN_NPROBE:-48}
"$P/bf_serve.sh" stop; sleep 35; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_KEEP_CACHE=0 "$P/bf_serve.sh" start "$mem" 18100 store </dev/null >"$O/start.out" 2>&1 || { echo start failed; exit 1; }
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
run() { # ns cpu parts clients
  ( cd "$N" && NQ_ENGINE=blowfish taskset -c $2 uv run --group others python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace $1 --tag "$label-$1-$3" --cpus $2 --parts $3 --clients ${4:-8} --out "$HOME/results/mc1d/nq.jsonl" 2>&1 | tail -1 ); }
# warm both (alternating in time: the two passes run at once), then throughput on both at once
run nq 6 quality > "$O/q-nq.txt" & a=$!; run nq2 7 quality > "$O/q-nq2.txt" & b=$!; wait $a $b
curl -s localhost:18100/metrics | grep -E '^blowfish_' | grep -v quantile > "$O/metrics-warm.txt"
run nq 6 throughput 8 > "$O/t-nq.txt" & a=$!; run nq2 7 throughput 8 > "$O/t-nq2.txt" & b=$!; wait $a $b
{ echo "== cgroup"; cat $CG/memory.current $CG/memory.peak 2>/dev/null; grep -E '^(anon|file) ' $CG/memory.stat; echo "== events"; cat $CG/memory.events; } > "$O/mem-end.txt"
curl -s localhost:18100/metrics | grep -E '^blowfish_' | grep -v quantile > "$O/metrics-end.txt"
echo "peak=$(systemctl show pl-blowfish.scope -p MemoryPeak --value | awk '{printf "%d MiB", $1/1048576}')" | tee "$O/peak.txt"
"$P/bf_serve.sh" stop
