#!/usr/bin/env bash
# Measure vector throughput in nq2 after five minutes of hybrid queries on nq in the same cgroup.
# Usage: mc1f_mixed.sh LABEL [MEM_GIB=8]   (BF_BIN picks the binary)
set -euo pipefail
source ~/.pl_env
export PATH="$HOME/.local/bin:$PATH"
export NQ_QUALITY_K=10 BLOWFISH_ANN_NPROBE=${BLOWFISH_ANN_NPROBE:-48} NQ_ENGINE=blowfish

label=$1
mem=${2:-8}
players=$HOME/src/bench/players
nq=$HOME/src/bench/nq
hybrid=$HOME/src/bench/hybrid
data=/mnt/nvme/data
results=$HOME/results/${MC_ROUND:-mc1f}
out=$results/$label
url=http://127.0.0.1:18100
cg=/sys/fs/cgroup/system.slice/pl-blowfish.scope

mkdir -p "$out"
"$players/bf_serve.sh" stop
trap '"$players/bf_serve.sh" stop' EXIT
sleep 35
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_KEEP_CACHE=0 "$players/bf_serve.sh" start "$mem" 18100 store </dev/null >"$out/start.out" 2>&1

snapshot() {
  curl -fsS "$url/metrics" >"$out/metrics-$1.txt"
  cat "$cg/memory.events" >"$out/memory-events-$1.txt"
  awk '/^(anon|file) /' "$cg/memory.stat" >"$out/memory-stat-$1.txt"
}

(
  cd "$hybrid"
  taskset -c 6,7 uv run python measure.py "$data" --engine blowfish --url "$url" --ns nq \
    --tag "$label-a" --shapes hybrid --heat-seconds 300 --out "$results/mixed.jsonl"
) | tee "$out/hybrid.txt"
snapshot after-a
(
  cd "$nq"
  taskset -c 6,7 uv run --group others python -I measure.py "$data" --base-url "$url" \
    --namespace nq2 --tag "$label-b" --cpus 6,7 --parts quality,latency,throughput --clients 1,4,16 \
    --out "$results/nq.jsonl"
) | tee "$out/vector.txt"
snapshot after-b
