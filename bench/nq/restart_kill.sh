#!/usr/bin/env bash
# Round RM1: kill -9 a restart that is replaying a WAL backlog in prefixes, restart again, and check that every
# acknowledged row is present. Usage: restart_kill.sh WORK ROWS [PORT]   (WORK/snap is a store with a WAL backlog;
# BIN is the server; KILL_AFTER is how many published prefixes to wait for, default 3.) Servers stop by PID.
set -euo pipefail
W=$(realpath -m "$1"); ROWS=$2; PORT=${3:-18100}
BIN=${BIN:?BIN}; URL=http://127.0.0.1:$PORT
start() { "$BIN" serve --listen "127.0.0.1:$PORT" --storage-url "file://$W/store" >"$1" 2>&1 & echo $! >"$W/server.pid"; }
alive() { kill -0 "$(cat "$W/server.pid")" 2>/dev/null; }
rm -rf "$W/store"; cp -a "$W/snap" "$W/store"
BF_TRACE_STAGES=1 start "$W/kill1.log"
until [ "$(grep -a -c 'STAGE idx done' "$W/kill1.log")" -ge "${KILL_AFTER:-3}" ]; do sleep 0.2; alive || { echo "server died"; exit 1; }; done
kill -9 "$(cat "$W/server.pid")"; sleep 1
echo "killed after $(grep -a -c 'STAGE idx done' "$W/kill1.log") published prefixes; wal slots: $(ls "$W/store/ns/nq/wal" | wc -l)"
BF_TRACE_STAGES=1 start "$W/kill2.log"
until curl -s -o /dev/null "$URL/"; do sleep 0.2; done
t0=$(date +%s)
# Strong reads include every acknowledged write, indexed or not; the count must equal the rows loaded.
count() { curl -s "$URL/v2/namespaces/nq/query" -H 'content-type: application/json' -d '{"aggregate_by":{"n":["Count"]},"consistency":{"level":"strong"}}' | python3 -c 'import sys,json; d=json.load(sys.stdin); print(d.get("aggregations",{}).get("n", d))'; }
echo "rows after the kill: $(count) (expected $ROWS)"
until [ "$(grep -a -c 'STAGE idx done' "$W/kill2.log")" -ge 1 ] && [ "$(( $(date +%s) - t0 ))" -gt "${SETTLE:-240}" ]; do sleep 2; alive || { echo "server died"; exit 1; }; done
echo "rows after indexing: $(count)"
echo "peak RSS second run: $(awk '/VmHWM/ {print $2/1024 " MiB"}' /proc/$(cat "$W/server.pid")/status)"
kill "$(cat "$W/server.pid")"; while alive; do sleep 0.5; done
