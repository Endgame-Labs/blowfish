#!/usr/bin/env bash
# Round RA1: restart after a kill between the last slab upload and the install, on NQ.
# Usage: adopt.sh prepare|unchanged|changed|rebuild WORK DATA [PORT]
#   prepare:   load NQ (vectors only), wait for the finished build's record, kill -9, snapshot the store.
#   unchanged: restore the snapshot, restart, and time restart -> tier installed (the build is adopted).
#   changed:   as unchanged, after one row was written before the restart (adoption rejected, rebuild).
#   rebuild:   as unchanged with the record deleted: the pre-adoption path (v0.1.86 behavior).
# Every run stops its server by PID. Server: BIN (default target/release/blowfish), CPUs 0-5.
set -euo pipefail
MODE=$1; W=$(realpath -m "$2"); DATA=$(realpath "$3"); PORT=${4:-18100}
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BIN=${BIN:-$ROOT/target/release/blowfish}
HERE="$(cd "$(dirname "$0")" && pwd)"
URL=http://127.0.0.1:$PORT
mkdir -p "$W"
start() { # LOG [ENV=...]
  local log=$1; shift
  env "$@" systemd-run --user --scope --quiet -p MemoryMax="${NQ_MEM:-8G}" -p MemorySwapMax=0 taskset -c 0-5 "$BIN" serve --listen "127.0.0.1:$PORT" --storage-url "file://$W/store" >"$log" 2>&1 &
  echo $! >"$W/server.pid"
}
stop_term() { kill "$(cat "$W/server.pid")"; while kill -0 "$(cat "$W/server.pid")" 2>/dev/null; do sleep 0.5; done; }
wait_ready() { until curl -s -o /dev/null "$URL/"; do sleep 0.2; done; }
rss() { awk '/VmHWM/ {print $2/1024 " MiB peak RSS"}' "/proc/$(cat "$W/server.pid")/status"; }
case $MODE in
prepare)
  rm -rf "$W/store" "$W/snap"; mkdir -p "$W/store"
  start "$W/prepare.log"; wait_ready
  (cd "$HERE" && uv run python -I load.py "$DATA" --base-url "$URL" --namespace nq --vectors-only --rows "${ROWS:-0}")
  t0=$(date +%s)
  until compgen -G "$W/store/ns/nq/indexer/built-*.json" >/dev/null; do sleep 0.005; [ $(( $(date +%s) - t0 )) -lt 3000 ] || { echo "no finished build"; exit 1; }; done
  echo "finished build recorded $(( $(date +%s) - t0 )) s after the load"
  kill -9 "$(cat "$W/server.pid")"; sleep 1
  ls "$W"/store/ns/nq/indexer/ | head -20; ls "$W"/store/ns/nq/slabs | wc -l
  cp -a "$W/store" "$W/snap" ;;
unchanged|changed|rebuild)
  rm -rf "$W/store"; cp -a "$W/snap" "$W/store"
  ls "$W"/store/ns/nq/slabs >"$W/slabs.before"
  if [ "$MODE" = rebuild ]; then rm -f "$W"/store/ns/nq/indexer/built-*.json; fi
  if [ "$MODE" = changed ]; then
    start "$W/write.log" BLOWFISH_INDEXING=false BLOWFISH_MAX_UNINDEXED_BYTES=34359738368; wait_ready
    (cd "$HERE" && uv run python -I adopt_client.py write "$DATA" "$URL"); kill -9 "$(cat "$W/server.pid")"; sleep 1
  fi
  touch "$W/marker"; sleep 1
  t0=$(date +%s.%N); start "$W/$MODE.log"
  until grep -q "tier installed" "$W/$MODE.log"; do
    sleep 0.2; kill -0 "$(cat "$W/server.pid")" || { echo "server died"; exit 1; }
    [ "$(echo "$(date +%s.%N) - $t0 < 1500" | bc)" = 1 ] || { echo timeout; exit 1; }
  done
  t1=$(date +%s.%N)
  echo "$MODE: restart to installed tier $(echo "$t1 - $t0" | bc) s"
  grep -E "adopt|tier installed|finished build" "$W/$MODE.log" | cut -c1-240 | tail -5
  echo "slab objects written since the restart: $(find "$W/store/ns/nq/slabs" -type f -newer "$W/marker" | wc -l) (before: $(find "$W/store/ns/nq/slabs" -type f -not -newer "$W/marker" | wc -l))"
  rss
  (cd "$HERE" && uv run python -I adopt_client.py query "$DATA" "$URL" "$W/$MODE.top10.json" 500)
  stop_term ;;
esac
