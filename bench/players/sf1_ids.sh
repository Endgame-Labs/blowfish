#!/usr/bin/env bash
# Round SF1, on the PL2 box: one binary, one warm graph, then the answer digest, latency, and q/s at 1, 4, and 16 clients,
# eventual and strong, with the server's CPU-ms per query read from /proc. The NQ store is copied to $PL_PREFIX/nq first.
# Usage: sf1_ids.sh LABEL BINARY   (results append to ~/results/sf1.jsonl)
set -uo pipefail
source ~/.pl_env
LABEL=$1; BIN=$2
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; F="$HOME/src/bench/filtered"; D=/mnt/nvme/data
OUT=$HOME/results/sf1.jsonl; mkdir -p "$HOME/results" "$HOME/logs"
export NQ_QUALITY_K=10 NQ_ENGINE=blowfish
"$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
BF_BIN=$BIN BF_KEEP_CACHE=1 BF_ENV="BLOWFISH_ANN_NPROBE=48" "$P/bf_serve.sh" start 24 18100 store
pid=""; for p in $(cat /sys/fs/cgroup/system.slice/pl-blowfish.scope/cgroup.procs); do
  [ "$(readlink /proc/$p/exe)" = "$(readlink -f "$BIN")" ] && pid=$p; done
echo "server pid $pid"
( cd "$F" && taskset -c 6,7 uv run python heat.py $D --url http://127.0.0.1:18100 --namespace nq --filter none --clients 4 --minutes 30 ) | tail -2
curl -s localhost:18100/_blowfish/v1/status | python3 -c 'import json,sys; d=json.load(sys.stdin)["hot_graphs"].get("nq",{}); print("graph usable:", [(g.get("calibration") or {}).get("usable") for g in d.get("graphs",[])], "answered:", d.get("answered"))'
ticks() { awk '{print $14+$15}' /proc/$pid/stat; }   # utime + stime, in clock ticks
hz=$(getconf CLK_TCK)
for c in eventual strong; do
  ( cd "$N" && taskset -c 6,7 uv run python -I "$P/sf1_digest.py" $D --consistency $c ) | sed "s/^/$LABEL /" | tee -a "$HOME/results/sf1-digest.txt"
  ( cd "$N" && taskset -c 6,7 uv run python -I "$P/sf1_digest.py" $D --consistency $c --include empty ) | sed "s/^/$LABEL empty /" | tee -a "$HOME/results/sf1-digest.txt"
  for clients in 1 4 16; do for rep in 1 2 3; do
    t0=$(ticks)
    ( cd "$N" && NQ_CONSISTENCY=$c taskset -c 6,7 uv run python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace nq \
        --tag "sf1-$LABEL-$c-c$clients-r$rep" --cpus 6,7 --parts throughput --clients $clients --out "$OUT" | tail -1 )
    t1=$(ticks)
    echo "{\"tag\": \"sf1-$LABEL-$c-c$clients-r$rep\", \"cpu_ms_per_query\": $(python3 -c "print(($t1-$t0)/$hz*1000/2000)")}" | tee -a "$OUT"
  done; done
  t0=$(ticks)
  ( cd "$N" && NQ_CONSISTENCY=$c taskset -c 6,7 uv run python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace nq \
      --tag "sf1-$LABEL-$c-latency" --cpus 6,7 --parts latency --out "$OUT" | tail -1 )
  t1=$(ticks)
  echo "{\"tag\": \"sf1-$LABEL-$c-latency\", \"cpu_ms_per_query\": $(python3 -c "print(($t1-$t0)/$hz*1000/2000)")}" | tee -a "$OUT"
done
"$P/bf_serve.sh" stop
