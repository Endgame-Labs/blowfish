#!/usr/bin/env bash
# Round PL3, row 6: blowfish's NQ memory-cap rows on current main, before MC1 (the memory-cap fix). Same method as PL1's
# run_nq.sh cap: 48 probes, a restart at each cap with the page cache and blowfish's disk cache dropped, then the latency and
# throughput parts. Strong (PL1's setting) first and eventual second, on the same server. Results append to
# ~/results/pl3-caps.jsonl; the cgroup peak and any OOM kill to ~/results/pl3-caps-status.jsonl.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; D=/mnt/nvme/data; OUT=$HOME/results/pl3-caps.jsonl; ST=$HOME/results/pl3-caps-status.jsonl
export NQ_QUALITY_K=10 NQ_ENGINE=blowfish
for m in ${CAPS:-16 8 4}; do
  "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  BF_KEEP_CACHE=0 BF_ENV="BLOWFISH_ANN_NPROBE=48" "$P/bf_serve.sh" start "$m" 18100 hybrid || { echo "{\"cap_gib\": $m, \"status\": \"failed to start\"}" >> "$ST"; continue; }
  for c in strong eventual; do
    ( cd "$N" && NQ_CONSISTENCY=$c timeout 1500 taskset -c 6,7 uv run python -I measure.py $D --base-url http://127.0.0.1:18100 --namespace nq \
        --tag "pl3-cap${m}g-$c" --cpus 6,7 --parts latency,throughput --out "$OUT" 2>&1 | tail -1 | cut -c1-300 )
  done
  peak=$(systemctl show pl-blowfish.scope -p MemoryPeak --value 2>/dev/null | awk '{printf "%d", $1/1048576}')
  oom=$(sudo journalctl -k --since "-30min" 2>/dev/null | grep -c -i "out of memory\|oom-kill")
  alive=$(pgrep -x blowfish | wc -l)
  echo "{\"cap_gib\": $m, \"peak_mib\": \"$peak\", \"kernel_oom_lines\": $oom, \"server_alive\": $alive}" >> "$ST"
done
"$P/bf_serve.sh" stop
