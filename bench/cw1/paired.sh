#!/usr/bin/env bash
# Round CW1 paired runs on one host. Usage: paired.sh BASE_BIN CAND_BIN
# Server on CPUs 0-5 (3 GiB cache, indexing off), clients on CPUs 6-7, stores under ROOT (default ~/cw):
#   store-settled (mask-free tier) and del-d10 (10 percent deleted, masked tier).
# For each store the two binaries alternate A B B A; every run is a fresh server. Prints one JSON line per run.
#   fresh:  bench/nq/measure.py --parts latency,throughput --clients 16 (RV2's harness: the first 1,000 queries
#           warm, then 2,000 queries once, so a tier that is still filling pays for it)
#   steady: bench/cw1/passes.py (six passes; the median of passes 2 to 6, then 1-client latency)
#   cold:   drop the page cache, fresh server, the first 1,000 queries (--first-pass)
# Recall is checked separately: snap.py's sha256 of all ordered results must match between binaries.
set -euo pipefail
ROOT=${ROOT:-$HOME/cw}; cd "$ROOT"; export PATH=$HOME/.local/bin:$PATH
BASE=$1; CAND=$2; ORDER=${ORDER:-"A B B A"}
bin() { [ "$1" = A ] && echo "$BASE" || echo "$CAND"; }
start() { # BIN STORE
  env BLOWFISH_INDEXING=false BLOWFISH_CACHE_MEMORY_BYTES=3221225472 BLOWFISH_RETENTION_MS=3600000 \
    nohup taskset -c 0-5 "$1" serve --listen 127.0.0.1:18100 --storage-url "file://$ROOT/$2" >logs/server-paired.log 2>&1 &
  echo $! >server.pid; sleep 0.5; kill -0 "$(cat server.pid)"
  until curl -s -o /dev/null http://127.0.0.1:18100/; do sleep 0.2; done
}
stop() { kill "$(cat server.pid)"; while kill -0 "$(cat server.pid)" 2>/dev/null; do sleep 0.3; done; }
curl -s -o /dev/null http://127.0.0.1:18100/ && { echo "port busy" >&2; exit 1; }
for STORE in ${STORES:-store-settled del-d10}; do
  for MODE in ${MODES:-fresh steady cold}; do
    for X in $ORDER; do
      B=$(bin $X); TAG="$STORE-$MODE-$X-$(basename "$B")"
      case $MODE in
      fresh)
        start "$B" "$STORE"
        taskset -c 6,7 uv run --with numpy python -I nq/measure.py data --tag "$TAG" --parts latency,throughput --clients 16 --cpus 6,7 --out "results/$TAG.jsonl" | tail -1
        stop ;;
      steady)
        start "$B" "$STORE"
        taskset -c 6,7 uv run --with numpy python -I passes.py data --nq-dir nq --tag "$TAG" --clients 16 --passes 6 --cpus 6,7
        stop ;;
      cold)
        sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
        start "$B" "$STORE"
        taskset -c 6,7 uv run --with numpy python -I nq/measure.py data --tag "$TAG" --parts latency --first-pass --cpus 6,7 --out "results/$TAG.jsonl" | tail -1
        stop ;;
      esac
    done
  done
done
