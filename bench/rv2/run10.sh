#!/usr/bin/env bash
# Round RV2, 10M (one EC2 host, ROOT default ~/rv1): a private copy of the retained checkpoint (store10-orig, namespace
# wikipedia-10m), 40 percent of its rows deleted, then repack or recluster, then queries.
#   run10.sh ids ORACLE.npz             write del10.ids: ids with id % 5 in {0,1}, minus the oracle's truth ids
#   run10.sh del                        store10-orig -> del10 with those ids deleted and indexed
#   run10.sh arm MODE                    del10 -> arm10-MODE (none|repack|recluster), reclaim, GC, warm queries, then 3 cold runs
set -euo pipefail
ROOT=${ROOT:-$HOME/rv1}; EX=${EX:-$ROOT/rv1_repack}; BIN=${BIN:-$ROOT/blowfish}; NS=wikipedia-10m; cd "$ROOT"
HERE=$(cd "$(dirname "$0")" && pwd); export PATH=$HOME/.local/bin:$PATH; ORACLE=$ROOT/oracle-10m.npz
run() { taskset -c 0-5 "$EX" "$@"; }
start() {
  BLOWFISH_INDEXING=false BLOWFISH_CACHE_MEMORY_BYTES=3221225472 BLOWFISH_RETENTION_MS=3600000 \
    nohup taskset -c 0-5 "$BIN" serve --listen 127.0.0.1:18100 --storage-url "file://$1" >"logs/server-$2.log" 2>&1 &
  echo $! >server.pid
  until curl -s -o /dev/null http://127.0.0.1:18100/; do sleep 0.2; done
}
stop() { kill "$(cat server.pid)"; while kill -0 "$(cat server.pid)" 2>/dev/null; do sleep 0.3; done; }
case $1 in
ids)
  uv run --with numpy python -I - "$2" <<'PY'
import sys, numpy as np
t = np.load(sys.argv[1])["ann_ids"].ravel()
ids = np.arange(10_000_000, dtype=np.int64)
keep = (ids % 5 < 2) & ~np.isin(ids, t)
np.flatnonzero(keep).astype("<u4").tofile("del10.ids")
print({"deleted": int(keep.sum()), "share": float(keep.mean())})
PY
  ;;
del)
  rm -rf del10; cp -a store10-orig del10
  run "$ROOT/del10" "$NS" delete-file del10.ids | tee logs/del10.json
  run "$ROOT/del10" "$NS" gc >/dev/null ;;
arm)
  MODE=$2; COLD=all; D=arm10-$MODE; rm -rf "$D" scratch10; cp -a del10 "$D"; sync
  case $MODE in
  none) ;;
  repack) run "$ROOT/$D" "$NS" repack | tee "logs/step10-$MODE-$COLD.json" ;;
  recluster) run "$ROOT/$D" "$NS" recluster "$ROOT/scratch10" | tee "logs/step10-$MODE-$COLD.json" ;;
  esac
  run "$ROOT/$D" "$NS" gc | tee "logs/gc10-$MODE.json"
  run "$ROOT/$D" "$NS" describe | tee "logs/describe10-$MODE.json"
  python3 "$HERE/../rv1/inventory.py" "$D" | tail -2 | tee "logs/inv10-$MODE.txt"
  rm -rf scratch10
  start "$ROOT/$D" "10-$MODE"
  taskset -c 6,7 uv run --with numpy python -I "$HERE/q10.py" "$ORACLE" --out "results/q10-$MODE-warm.json" | tail -1
  stop
  for n in 1 2 3; do
    sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null
    start "$ROOT/$D" "10-$MODE"
    taskset -c 6,7 uv run --with numpy python -I "$HERE/q10.py" "$ORACLE" --cold --out "results/q10-$MODE-cold$n.json" | tail -1
    stop
  done
  [ "${KEEP:-}" = 1 ] || rm -rf "$D" ;;
esac
