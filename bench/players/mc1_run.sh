#!/usr/bin/env bash
# One memory-cap run on the MC1 box. Usage: mc1_run.sh LABEL MEM_GIB [extra BLOWFISH_* env as VAR=val ...]
# Writes ~/results/${MC_ROUND:-mc1}/<label>/{metrics-warm.txt,metrics-end.txt,mem-*.txt,measure.txt} and appends to ~/results/${MC_ROUND:-mc1}/nq.jsonl
set -uo pipefail
source ~/.pl_env; export PATH=$HOME/.local/bin:$PATH
label=$1; mem=$2; shift 2
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; D=/mnt/nvme/data
O=$HOME/results/${MC_ROUND:-mc1}/$label; mkdir -p "$O"
export NQ_QUALITY_K=10 BLOWFISH_ANN_NPROBE=${BLOWFISH_ANN_NPROBE:-48}
for kv in "$@"; do export "$kv"; done
"$P/bf_serve.sh" stop; sleep 35; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_KEEP_CACHE=0 "$P/bf_serve.sh" start "$mem" 18100 store </dev/null >"$O/start.out" 2>&1 || { echo start failed; exit 1; }
PID=$(ss -ltnpH "sport = :18100" | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); echo $PID > "$O/pid"
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
snap() { # tag
  curl -s localhost:18100/metrics | grep -E '^blowfish_' | grep -v 'quantile' > "$O/metrics-$1.txt"
  { echo "== smaps_rollup"; grep -E 'Rss|Pss_Anon|Pss_File|Anonymous|Shared' /proc/$PID/smaps_rollup
    echo "== cgroup"; cat $CG/memory.current $CG/memory.peak 2>/dev/null; grep -E '^(anon|file|file_mapped|shmem|slab|kernel|active_file|inactive_file) ' $CG/memory.stat
    echo "== events"; cat $CG/memory.events 2>/dev/null; } > "$O/mem-$1.txt"
}
meas() { ( cd "$N" && NQ_ENGINE=blowfish taskset -c 6,7 uv run --group others python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace nq --tag "$label-$1" --cpus 6,7 --parts "$2" --out "$HOME/results/${MC_ROUND:-mc1}/nq.jsonl" 2>&1 | tail -1 ); }
snap start
meas warmup quality | tee "$O/quality.txt"
snap afterquality
meas main latency,throughput | tee "$O/measure.txt"
snap end
( cd "$N" && taskset -c 6,7 uv run --group others python -I ../players/digest.py $D --n 1000 2>&1 | tail -1 ) | tee "$O/digest.txt"
echo "peak=$(systemctl show pl-blowfish.scope -p MemoryPeak --value | awk '{printf "%d MiB", $1/1048576}')" | tee "$O/peak.txt"
"$P/bf_serve.sh" stop
