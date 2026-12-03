#!/usr/bin/env bash
# Load NQ into Qdrant, LanceDB, OpenSearch, and ParadeDB, one at a time, leaving each engine's data on the NVMe.
# Usage: load_all.sh [engine ...]   (default: all four). Logs to $PL_LOG (default ~/logs).
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH
D=/mnt/nvme/data; R=/mnt/nvme/run; L=${PL_LOG:-$HOME/logs}; mkdir -p "$L" "$R"
cd "$HOME/src/bench/nq"; P="$HOME/src/bench/players"
for e in "${@:-qdrant lancedb opensearch paradedb}"; do
  for e in $e; do
  s=$(date +%s); echo "== $e start $(date -u +%T)" | tee -a "$L/load.log"
  case $e in
  qdrant) "$P/engines.sh" start qdrant 24
    taskset -c 6,7 uv run --group others python -I qdrant.py $D --url http://127.0.0.1:18110 > "$L/load-qdrant.log" 2>&1
    "$P/engines.sh" stop qdrant;;
  lancedb) "$P/capped.sh" 24 ${PL_ENGINE_CPUS:-0-5} uv run --group others python -I lance.py build $D $R/lance > "$L/load-lancedb.log" 2>&1;;
  opensearch) "$P/engines.sh" start opensearch 24
    taskset -c 6,7 uv run --group others python -I opensearch.py $D --url http://127.0.0.1:18120 > "$L/load-opensearch.log" 2>&1
    "$P/engines.sh" stop opensearch;;
  paradedb) "$P/engines.sh" start paradedb 24
    taskset -c 6,7 uv run --group others python -I paradedb.py $D --dsn postgresql://postgres:pw@127.0.0.1:18130/postgres > "$L/load-paradedb.log" 2>&1
    "$P/engines.sh" stop paradedb;;
  esac
  echo "== $e done in $(( $(date +%s) - s )) s" | tee -a "$L/load.log"
  done
done
