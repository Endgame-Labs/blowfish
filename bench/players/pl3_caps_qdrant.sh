#!/usr/bin/env bash
# Round PL3: Qdrant under memory caps on the hybrid collection `nq` (float32 dense vectors, so a larger working set than PL1's
# float16 collection). A restart at each cap with the page cache emptied, hnsw_ef 64, latency and throughput parts.
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; D=/mnt/nvme/data; OUT=$HOME/results/pl3-caps-qdrant.jsonl
for m in ${CAPS:-16 8 4}; do
  "$P/engines.sh" stop qdrant; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  "$P/engines.sh" start qdrant "$m"
  until curl -s localhost:18110/collections/nq | grep -q '"status":"green"'; do sleep 5; done
  ( cd "$N" && NQ_QUALITY_K=10 NQ_ENGINE=qdrant QDRANT_EF=64 QDRANT_VECTOR_NAME=dense timeout 1500 taskset -c 6,7 uv run python -I measure.py $D \
      --base-url http://127.0.0.1:18110 --namespace nq --tag "pl3-cap${m}g-qdrant" --cpus 6,7 --parts latency,throughput --out "$OUT" 2>&1 | tail -1 | cut -c1-300 )
  echo "{\"cap_gib\": $m, \"docker_oom\": \"$(docker inspect -f '{{.State.OOMKilled}}' pl-qdrant)\"}" >> ~/results/pl3-caps-qdrant-status.jsonl
done
"$P/engines.sh" stop qdrant
