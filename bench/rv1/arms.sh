#!/usr/bin/env bash
# Round RV1 arms on one host: prepare a 40-percent-deleted copy, then recluster (or, with the
# rv1-repack prototype's example, repack) a private
# copy of it and settle (GC at zero retention), printing the step JSON and the inventory.
# Usage:
#   arms.sh prep                  store-settled -> store-del40 (delete 40 percent, index, GC)
#   arms.sh arm NAME MODE [cold]  store-del40 -> arm-NAME, run MODE (repack|recluster|none), GC
# Environment: EX (rv1_maint binary; the `repack` mode needs the rv1-repack prototype branch's `rv1_repack` build), ROOT (work dir, default ~/rv1). Everything runs pinned to CPUs 0-5.
set -euo pipefail
ROOT=${ROOT:-$HOME/rv1}; EX=${EX:-$ROOT/rv1_maint}; cd "$ROOT"
run() { taskset -c 0-5 "$EX" "$@"; }
inv() { python3 "$ROOT/rv1/inventory.py" "$1" "${2:-}"; }
case $1 in
prep)
  rm -rf store-del40; cp -a store-settled store-del40
  run "$ROOT/store-del40" nq delete | tee logs/prep-delete.json
  run "$ROOT/store-del40" nq gc | tee logs/prep-gc.json
  inv store-del40 | tee logs/inv-del40.txt ;;
arm)
  NAME=$2 MODE=$3; D=arm-$NAME
  rm -rf "$D" "$ROOT/scratch-$NAME"; cp -a store-del40 "$D"; sync
  if [ "${4:-}" = cold ]; then echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; fi
  case $MODE in
  none) ;;
  repack) run "$ROOT/$D" nq repack | tee "logs/arm-$NAME.step.json" ;;
  recluster) run "$ROOT/$D" nq recluster "$ROOT/scratch-$NAME" | tee "logs/arm-$NAME.step.json" ;;
  esac
  run "$ROOT/$D" nq gc | tee "logs/arm-$NAME.gc.json"
  inv "$D" | tee "logs/arm-$NAME.inv.txt"
  inv "$D" --json > "logs/arm-$NAME.inv.json"
  rm -rf "$ROOT/scratch-$NAME" ;;
esac
