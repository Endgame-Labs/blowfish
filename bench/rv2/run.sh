#!/usr/bin/env bash
# Round RV2 driver on one EC2 host (ROOT, default ~/rv1; binaries EX=rv1_repack example and BIN=blowfish).
#   run.sh settle                       store-orig -> store-settled (upgrade passes, GC)
#   run.sh mkdel TAG KIND ARGS...       write del/TAG.ids and del/TAG.truth.npy (see mkdel.py)
#   run.sh del TAG                      store-settled -> del-TAG with TAG's ids deleted and indexed (no reclaim: indexing off)
#   run.sh arm TAG MODE [cold]          del-TAG -> arm-TAG-MODE (MODE none|repack|recluster), reclaim, GC, then queries:
#                                       warm: recall@10/@100 on the live truth, p50/p90, q/s at 16 clients
#                                       cold: drop caches, fresh server, first 1,000 queries, p50/p90
# Server CPUs 0-5, 3 GiB raw cache, no disk cache, indexing off; clients CPUs 6-7; maintenance on CPUs 0-5.
set -euo pipefail
ROOT=${ROOT:-$HOME/rv1}; EX=${EX:-$ROOT/rv1_repack}; BIN=${BIN:-$ROOT/blowfish}; cd "$ROOT"
HERE=$(cd "$(dirname "$0")" && pwd); export PATH=$HOME/.local/bin:$PATH
run() { taskset -c 0-5 "$EX" "$@"; }
start() {
  env ${NPROBE:+BLOWFISH_ANN_NPROBE=$NPROBE} BLOWFISH_INDEXING=${INDEXING:-false} ${CACHE_ENV:-BLOWFISH_CACHE_MEMORY_BYTES=3221225472} BLOWFISH_RETENTION_MS=3600000 \
    nohup taskset -c 0-5 "$BIN" serve --listen 127.0.0.1:18100 --storage-url "file://$1" >"logs/server-$2.log" 2>&1 &
  echo $! >server.pid
  until curl -s -o /dev/null http://127.0.0.1:18100/; do sleep 0.2; done
}
stop() { kill "$(cat server.pid)"; while kill -0 "$(cat server.pid)" 2>/dev/null; do sleep 0.3; done; }
case $1 in
sweep)
  # sweep TAG MODE NPROBE...: one arm built once, then quality and warm latency at each explicit nprobe (default is 64).
  TAG=$2; MODE=$3; shift 3; D=arm-$TAG-$MODE
  [ -d "$D" ] || { echo "run 'KEEP=1 run.sh arm $TAG $MODE' first"; exit 1; }
  for NP in "$@"; do
    NPROBE=$NP start "$ROOT/$D" "$TAG-$MODE-np$NP"
    taskset -c 6,7 uv run --with numpy python -I "$HERE/snap.py" "del/$TAG.truth.npy" --queries data/queries.npy --out "results/$TAG-$MODE-np$NP.snap.json" | sed "s/^/np=$NP /" | tee -a "results/sweep-$TAG-$MODE${SWEEPTAG:-}.txt"
    taskset -c 6,7 uv run --with numpy python -I "$ROOT/nq/measure.py" data --tag "$TAG-$MODE-np$NP" --parts latency,throughput --clients 16 --cpus 6,7 --out "results/$TAG-$MODE-np$NP.jsonl" | tail -1 | sed "s/^/np=$NP /" | tee -a "results/sweep-$TAG-$MODE${SWEEPTAG:-}.txt"
    stop
  done ;;
grow)
  # grow TAG: repack del-TAG, then run a server with indexing on, re-insert every deleted row in five batches, and log the
  # builds the trigger starts and the tier layout after each batch; finally recall against the original truth (all rows live again).
  TAG=$2; D=grow-$TAG; rm -rf "$D"; cp -a "del-$TAG" "$D"; sync
  run "$ROOT/$D" nq repack | tee "logs/step-grow-$TAG.json"
  run "$ROOT/$D" nq gc >/dev/null
  INDEXING=true start "$ROOT/$D" "grow-$TAG"
  N=$(( $(stat -c %s "del/$TAG.ids") / 4 )); B=$(( (N + 4) / 5 ))
  for k in 0 1 2 3 4; do
    taskset -c 6,7 uv run --with numpy python -I "$HERE/insert.py" data "del/$TAG.ids" --count $B --offset $((k * B)) | tee -a "logs/grow-$TAG.out"
    sleep 90
    echo "after batch $k:" | tee -a "logs/grow-$TAG.out"; grep -E "recluster: (starting|tier installed|deferred)|repack: tier installed" "logs/server-grow-$TAG.log" | tail -4 | cut -c1-260 | tee -a "logs/grow-$TAG.out"
  done
  sleep 120; grep -E "recluster: (starting|tier installed)|repack: tier installed" "logs/server-grow-$TAG.log" | cut -c1-300 | tee -a "logs/grow-$TAG.out"
  taskset -c 6,7 uv run --with numpy python -I "$HERE/snap.py" data/truth.npy --queries data/queries.npy --out "results/grow-$TAG.snap.json" | tee -a "logs/grow-$TAG.out"
  stop
  run "$ROOT/$D" nq describe | tee -a "logs/grow-$TAG.out"
  rm -rf "$D" ;;
settle)
  rm -rf store-settled; cp -a store-orig store-settled
  run "$ROOT/store-settled" nq settle | tee logs/settle.json ;;
mkdel)
  TAG=$2; KIND=$3; shift 3
  taskset -c 0-5 uv run --with numpy python -I "$HERE/mkdel.py" data del "$TAG" "$KIND" "$@" | tee "logs/mkdel-$TAG.json" ;;
del)
  TAG=$2; rm -rf "del-$TAG"; cp -a store-settled "del-$TAG"
  run "$ROOT/del-$TAG" nq delete-file "del/$TAG.ids" | tee "logs/del-$TAG.json"
  run "$ROOT/del-$TAG" nq gc >/dev/null ;;
arm)
  TAG=$2; MODE=$3; COLD=${4:-warm}; D=arm-$TAG-$MODE; rm -rf "$D" "scratch-$TAG-$MODE"; cp -a "del-$TAG" "$D"; sync
  case $MODE in
  none) ;;
  repack) run "$ROOT/$D" nq repack | tee "logs/step-$TAG-$MODE-$COLD.json" ;;
  recluster) run "$ROOT/$D" nq recluster "$ROOT/scratch-$TAG-$MODE" | tee "logs/step-$TAG-$MODE-$COLD.json" ;;
  esac
  run "$ROOT/$D" nq gc | tee "logs/gc-$TAG-$MODE.json"
  run "$ROOT/$D" nq describe | tee "logs/describe-$TAG-$MODE.json"
  python3 "$HERE/../rv1/inventory.py" "$D" | tail -3 | tee "logs/inv-$TAG-$MODE.txt"
  rm -rf "scratch-$TAG-$MODE"
  if [ "$COLD" = cold ]; then
    sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    start "$ROOT/$D" "$TAG-$MODE"
    taskset -c 6,7 uv run --with numpy python -I "$ROOT/nq/measure.py" data --tag "$TAG-$MODE-cold" --parts latency --first-pass --cpus 6,7 --out "results/$TAG-$MODE-cold.jsonl" | tail -1
    stop
  else
    start "$ROOT/$D" "$TAG-$MODE"
    taskset -c 6,7 uv run --with numpy python -I "$HERE/snap.py" "del/$TAG.truth.npy" --queries data/queries.npy --out "results/$TAG-$MODE.snap.json" | tee "results/$TAG-$MODE.quality.json"
    taskset -c 6,7 uv run --with numpy python -I "$ROOT/nq/measure.py" data --tag "$TAG-$MODE-warm" --parts latency,throughput --clients 16 --cpus 6,7 --out "results/$TAG-$MODE-warm.jsonl" | tail -1
    stop
  fi
  [ "${KEEP:-}" = 1 ] || rm -rf "$D" ;;
esac
