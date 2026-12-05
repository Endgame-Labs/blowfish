#!/usr/bin/env bash
# Round PL3: Qdrant on NQ, same box and harnesses as blowfish. Qdrant 1.20.0 in Docker, CPUs 0-5, 24 GiB.
# Usage: pl3_qdrant.sh load      load the hybrid collection `nq` (dense f32 + server-side BM25), wait for green, stop
#        pl3_qdrant.sh hybrid    NB2's shapes (bm25, vector, hybrid, boost), id-only and hydrated
#        pl3_qdrant.sh vector    NQ vector sweep over hnsw_ef against the exact top 10, on the same collection
set -uo pipefail
P="$HOME/src/bench/players"; H="$HOME/src/bench/hybrid"; N="$HOME/src/bench/nq"; D=/mnt/nvme/data
OUT=$HOME/results/pl3-qdrant.jsonl; mkdir -p "$HOME/results" "$HOME/logs"; export PATH=$HOME/.local/bin:$PATH
case $1 in
load)
  "$P/engines.sh" start qdrant 24; cd "$H"; t=$(date +%s)
  taskset -c 6,7 uv run --group others python load_qdrant.py $D --f32 --shard 1 --shards 2 > ~/logs/pl3-qdrant-load1.log 2>&1 &
  s1=$!
  taskset -c 6,7 uv run --group others python load_qdrant.py $D --f32 --shard 0 --shards 2 > ~/logs/pl3-qdrant-load0.log 2>&1
  wait $s1; echo "qdrant load $(( $(date +%s) - t )) s" >> ~/results/pl3-load-times.txt
  "$P/engines.sh" stop qdrant;;
hybrid)
  "$P/engines.sh" start qdrant 24; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'; cd "$H"
  until curl -s localhost:18110/collections/nq | grep -q '"status":"green"'; do sleep 5; done
  taskset -c 6,7 uv run --group others python measure.py $D --engine qdrant --url http://127.0.0.1:18110 --ns nq \
    --tag pl3-qdrant${REP:+-$REP} --rss-docker pl-qdrant --out $HOME/results/pl3-hybrid${REP:+-$REP}.jsonl 2>&1 | tail -3 | cut -c1-300
  "$P/engines.sh" stop qdrant;;
vector)
  "$P/engines.sh" start qdrant 24; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'; cd "$N"
  until curl -s localhost:18110/collections/nq | grep -q '"status":"green"'; do sleep 5; done
  for ef in ${EFS:-64 128 256}; do
    NQ_QUALITY_K=10 NQ_ENGINE=qdrant QDRANT_EF=$ef QDRANT_VECTOR_NAME=dense taskset -c 6,7 uv run python -I measure.py $D \
      --base-url http://127.0.0.1:18110 --namespace nq --tag pl3-qdrant-ef$ef --cpus 6,7 --out "$OUT" 2>&1 | tail -1 | cut -c1-300
  done
  "$P/engines.sh" stop qdrant;;
esac
