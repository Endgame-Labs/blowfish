#!/usr/bin/env bash
# Round QF1: Qdrant 1.20 (already loaded by load.py into the pl-qdrant container's volume) on the NB1 filters: for each hnsw_ef, a
# recall pass and passes of 24,000 requests at 16 clients. Usage: qf1_qdrant.sh "ef list" "filters" [PASSES=3] [OUT]
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
efs=$1; filters=$2; passes=${3:-3}; out=${4:-$HOME/results/qf1-qdrant.jsonl}
docker start pl-qdrant >/dev/null 2>&1; until curl -sf http://127.0.0.1:18110/readyz >/dev/null; do sleep 1; done
cd "$HOME/src/bench/filtered"
for f in ${filters//,/ }; do for ef in $efs; do
  taskset -c 6,7 uv run --group others python qf1_drive.py qdrant /mnt/nvme/nb1 --tag "qdrant-ef$ef" --url http://127.0.0.1:18110 --namespace nb1 \
    --filters "$f" --knob "$ef" --passes "$passes" --total 24000 --warm 3000 --out "$out" | cut -c1-230
done; done
echo QDRANT-DONE
