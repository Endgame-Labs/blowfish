#!/usr/bin/env bash
# Round GY1: one fresh server of ~/bin/blowfish-NAME on the warm NQ store, then gy1_probe.py (ABAB windows during the build).
# usage: gy1_probe.sh NAME [WINDOWS] [SECONDS]
set -uo pipefail
source ~/.pl_env
ARM=$1; W=${2:-8}; S=${3:-30}
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/gy1/probe-$ARM-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
mkdir -p $CACHE
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/gy1}/store" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid
cd $H
taskset -c 6,7 uv run --group others python $P/gy1_probe.py $D --url http://127.0.0.1:$PORT --pid $PID --out $OUT/windows.jsonl --windows $W --seconds $S ${EXTRA:-} 2>&1 | cut -c1-900 | tee $OUT/probe.log
$P/bf_serve.sh stop
echo $OUT
