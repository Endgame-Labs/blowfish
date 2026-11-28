#!/usr/bin/env bash
# Round RM1: peak memory of a restart on full NQ, with an RSS timeline.
# Usage: restart_mem.sh prepare|restart WORK DATA [PORT]
#   prepare:  start a server, load NQ (vectors only), kill -9 the moment the load returns, snapshot the store.
#             With PREP_WAIT=built it first waits for the finished recluster build's record (the RA1 state).
#   restart:  restore the snapshot, start the server, and sample its RSS every second until a tier is installed
#             and indexing is idle (or TIMEOUT seconds). Writes WORK/<TAG>.rss (t_seconds rss_mib) and prints the peak.
# Environment: BIN (server binary), TAG (run label), ROWS (rows to load; 0 = all), NQ_MEM (cgroup MemoryMax; empty = none),
#   MODE_STATE (restart: norecord deletes the build record; changed writes a row first),
#   BF_MEM_LOG_SECS and the other server settings pass through. Every server is stopped by its recorded PID.
set -euo pipefail
MODE=$1; W=$(realpath -m "$2"); DATA=$(realpath "$3"); PORT=${4:-18100}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN=${BIN:-$ROOT/target/release/blowfish}
HERE="$(cd "$(dirname "$0")" && pwd)"
TAG=${TAG:-run}
URL=http://127.0.0.1:$PORT
mkdir -p "$W"
start() { # LOG
  local pre=()
  [ -n "${NQ_MEM:-}" ] && pre=(systemd-run --user --scope --quiet -p MemoryMax="$NQ_MEM" -p MemorySwapMax=0)
  "${pre[@]}" "$BIN" serve --listen "127.0.0.1:$PORT" --storage-url "file://$W/store" >"$1" 2>&1 &
  echo $! >"$W/server.pid"
}
alive() { kill -0 "$(cat "$W/server.pid")" 2>/dev/null; }
wait_ready() { until curl -s -o /dev/null "$URL/"; do sleep 0.2; alive || { echo "server died"; exit 1; }; done; }
rss_mib() { awk '/VmRSS/ {printf "%d", $2/1024}' "/proc/$(cat "$W/server.pid")/status" 2>/dev/null || echo 0; }
hwm_mib() { awk '/VmHWM/ {printf "%d", $2/1024}' "/proc/$(cat "$W/server.pid")/status" 2>/dev/null || echo 0; }
case $MODE in
prepare)
  rm -rf "$W/store" "$W/snap"; mkdir -p "$W/store"
  BF_MEM_LOG_SECS=5 start "$W/prepare.log"; wait_ready
  (cd "$HERE" && uv run python -I load.py "$DATA" --base-url "$URL" --namespace nq --vectors-only --rows "${ROWS:-0}")
  echo "load returned; peak RSS during load $(hwm_mib) MiB"
  if [ "${PREP_WAIT:-}" = built ]; then # wait for a finished recluster build's record (RA1), then kill
    t0=$(date +%s)
    until compgen -G "$W/store/ns/nq/indexer/built-*.json" >/dev/null; do sleep 0.05; [ $(( $(date +%s) - t0 )) -lt 3000 ] || { echo "no finished build"; exit 1; }; done
    echo "finished build recorded $(( $(date +%s) - t0 )) s after the load; peak RSS so far $(hwm_mib) MiB"
  fi
  kill -9 "$(cat "$W/server.pid")"; sleep 1
  du -sh "$W/store"; ls "$W/store/ns/nq/" ; cp -a "$W/store" "$W/snap" ;;
restart)
  rm -rf "$W/store"; cp -a "$W/snap" "$W/store"
  sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
  if [ "${MODE_STATE:-}" = norecord ]; then rm -f "$W"/store/ns/nq/indexer/built-*.json; fi
  if [ "${MODE_STATE:-}" = changed ]; then
    BLOWFISH_INDEXING=false BF_MAX_UNINDEXED_BYTES=34359738368 start "$W/write.log"; wait_ready
    (cd "$HERE" && uv run python -I adopt_client.py write "$DATA" "$URL"); kill -9 "$(cat "$W/server.pid")"; sleep 1
  fi
  t0=$(date +%s.%N); : >"$W/$TAG.rss"
  BF_MEM_LOG_SECS=2 BF_TRACE_STAGES=1 start "$W/$TAG.log"
  idle=0
  while alive; do
    t=$(echo "$(date +%s.%N) - $t0" | bc); echo "$t $(rss_mib)" >>"$W/$TAG.rss"
    if grep -q "tier installed" "$W/$TAG.log" 2>/dev/null; then idle=$((idle + 1)); [ $idle -gt "${SETTLE:-20}" ] && break; fi
    [ "$(echo "$t < ${TIMEOUT:-3000}" | bc)" = 1 ] || { echo timeout; break; }
    sleep 1
  done
  alive && echo "peak RSS $(hwm_mib) MiB, $(echo "$(date +%s.%N) - $t0" | bc) s" || echo "server died"
  if alive; then kill "$(cat "$W/server.pid")"; while alive; do sleep 0.5; done; fi ;;
esac
