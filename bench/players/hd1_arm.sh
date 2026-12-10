#!/usr/bin/env bash
# Round HD1: one fresh server of binary ~/bin/blowfish-NAME on the NB2 hybrid store, then hd1_drive.py.
# usage: hd1_arm.sh NAME TAG cold|warm [GRAPH=1] [PERF=secs]   (cold empties the disk cache; warm copies /mnt/nvme/cache-warm-seed)
# Needs ~/.pl_env. Wait 40 s after a stop for the single-writer lease.
set -uo pipefail
source ~/.pl_env
ARM=$1; TAG=${2:-$1}; MODE=${3:-warm}
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/hd1/$TAG-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
sudo rm -rf $CACHE
if [ "$MODE" = warm ]; then cp -a /mnt/nvme/cache-warm-seed $CACHE; else mkdir -p $CACHE; fi
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
export BF_MEM_LOG_SECS=10
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/hd1}/hybrid" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid; ls -l $HOME/bin/blowfish-$ARM > $OUT/binary.txt
cd $H
ARGS=; [ "${GRAPH:-0}" = 1 ] && ARGS="$ARGS --wait-graph"; [ -n "${PERF:-}" ] && ARGS="$ARGS --perf-record $PERF --perf-dir $OUT"
taskset -c 6,7 uv run --group others python $P/hd1_drive.py $D --url http://127.0.0.1:$PORT --pid $PID --label "$TAG" --out $HOME/results/hd1.jsonl $ARGS 2>&1 | cut -c1-900 >> $OUT/drive.log
{ grep -E "^(VmHWM|VmRSS)" /proc/$PID/status; curl -s localhost:$PORT/metrics | grep -E "^blowfish_(graph_memory_bytes|decoded_cache_bytes|cache_|alloc_bytes)"; } > $OUT/final.txt
$P/bf_serve.sh stop
echo DONE >> $OUT/drive.log; echo $OUT > $HOME/results/last-out
