#!/usr/bin/env bash
# MC1d: the tier-first case. Start blowfish in a cgroup of MEM_GIB, warm the vector tier with vector queries, then start the
# hybrid load without a restart, sampling memory and tier counters every 2 seconds.
# Usage: mc1d_tierfirst.sh LABEL MEM_GIB   (BF_BIN picks the binary, MC_ROUND picks the results directory)
set -uo pipefail
source ~/.pl_env; export PATH=$HOME/.local/bin:$PATH
label=$1; mem=$2
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; H="$HOME/src/bench/hybrid"; D=/mnt/nvme/data
R=$HOME/results/${MC_ROUND:-mc1d}
O=$R/$label; mkdir -p "$O"
export NQ_QUALITY_K=10 BLOWFISH_ANN_NPROBE=${BLOWFISH_ANN_NPROBE:-48}
"$P/bf_serve.sh" stop; sleep 35; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_KEEP_CACHE=0 "$P/bf_serve.sh" start "$mem" 18100 store </dev/null >"$O/start.out" 2>&1 || { echo start failed; exit 1; }
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
sample() { # phase
  m=$(curl -s --max-time 2 localhost:18100/metrics)
  b=$(echo "$m" | awk '/^blowfish_warm_tier_builds_total /{print $2}')
  c=$(echo "$m" | awk '/^blowfish_ann_compiled_queries_total /{print $2}')
  d=$(echo "$m" | awk '/^blowfish_warm_declined_total\{reason="no_tier"\}/{print $2}')
  echo -e "$(date +%s)\t$1\tanon=$(awk '/^anon /{print $2}' $CG/memory.stat 2>/dev/null)\tcur=$(cat $CG/memory.current 2>/dev/null)\toom=$(awk '/oom_kill /{print $2}' $CG/memory.events 2>/dev/null)\tbuilds=${b:-NA}\tcompiled=${c:-NA}\tno_tier=${d:-NA}"
}
phase=warm; ( while true; do sample $(cat "$O/phase" 2>/dev/null || echo warm); sleep 2; done ) > "$O/samples.tsv" 2>&1 &
SP=$!
echo warm > "$O/phase"
( cd "$N" && NQ_ENGINE=blowfish taskset -c 6,7 uv run --group others python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace nq --tag "$label-warm" --cpus 6,7 --parts quality --out "$R/nq.jsonl" 2>&1 | tail -1 ) | tee "$O/warm.txt"
sleep 4; echo hybrid > "$O/phase"
curl -s localhost:18100/metrics | grep -E '^blowfish_' | grep -v quantile > "$O/metrics-prehybrid.txt"
( cd "$H" && taskset -c 6,7 uv run python measure.py $D --engine blowfish --url http://127.0.0.1:18100 --ns nq --tag "$label" \
    --shapes hybrid --no-leg100 --lat-n 400 --qps-n 1000 --no-hydrate --rss-cgroup $CG --out "$R/hybrid.jsonl" 2>&1 | tail -3 ) | tee "$O/measure.txt"
echo done > "$O/phase"; sleep 3; kill $SP 2>/dev/null
{ echo "== cgroup"; cat $CG/memory.current $CG/memory.peak 2>/dev/null; grep -E '^(anon|file) ' $CG/memory.stat; echo "== events"; cat $CG/memory.events; } > "$O/mem-end.txt"
curl -s localhost:18100/metrics | grep -E '^blowfish_' | grep -v quantile > "$O/metrics-end.txt"
echo "peak=$(systemctl show pl-blowfish.scope -p MemoryPeak --value | awk '{printf "%d MiB", $1/1048576}')" | tee "$O/peak.txt"
sudo journalctl -k --since "-30min" 2>/dev/null | grep -i "oom\|killed process" | tail -3 > "$O/kernel-oom.txt"
"$P/bf_serve.sh" stop
