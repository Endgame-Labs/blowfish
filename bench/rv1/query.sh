#!/usr/bin/env bash
# Round RV1 queries: start a server on a store, then quality (ordered ids and distances, recall against the
# live truth), warm latency, and optionally cold first-pass latency, and stop the server.
# Usage: query.sh BIN STORE TAG [cold]   (cold: drop page caches, restart, first 1,000 queries without warm-up)
# Server: CPUs 0-5, 3 GiB raw cache, no disk cache, indexing off. Clients: CPUs 6-7.
set -euo pipefail
ROOT=${ROOT:-$HOME/rv1}; BIN=$1; STORE=$ROOT/$2; TAG=$3; MODE=${4:-warm}
mkdir -p "$ROOT/logs" "$ROOT/results"
start() {
  BLOWFISH_INDEXING=false BLOWFISH_CACHE_MEMORY_BYTES=3221225472 BLOWFISH_RETENTION_MS=3600000 \
    nohup taskset -c 0-5 "$BIN" serve --listen 127.0.0.1:18100 --storage-url "file://$STORE" >"$ROOT/logs/server-$TAG.log" 2>&1 &
  echo $! >"$ROOT/server.pid"
  until curl -s -o /dev/null http://127.0.0.1:18100/; do sleep 0.2; done
}
stop() { kill "$(cat "$ROOT/server.pid")"; while kill -0 "$(cat "$ROOT/server.pid")" 2>/dev/null; do sleep 0.3; done; }
export PATH=$HOME/.local/bin:$PATH
cd "$ROOT/rv1"
if [ "$MODE" = cold ]; then
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  start
  taskset -c 6,7 uv run --with numpy python -I ../nq/measure.py "$ROOT/data" --tag "$TAG-cold" --parts latency --first-pass --cpus 6,7 --out "$ROOT/results/$TAG-cold.jsonl" | tail -1
  stop
else
  start
  taskset -c 6,7 uv run --with numpy python -I snap.py "$ROOT/data" --live-truth --out "$ROOT/results/$TAG.snap.json" | tee "$ROOT/results/$TAG.quality.json"
  taskset -c 6,7 uv run --with numpy python -I ../nq/measure.py "$ROOT/data" --tag "$TAG-warm" --parts latency --cpus 6,7 --out "$ROOT/results/$TAG-warm.jsonl" | tail -1
  curl -s http://127.0.0.1:18100/metrics | grep -E "^blowfish_(ann_tier_fallbacks|exhaustive)" | head -5 || true
  stop
fi
