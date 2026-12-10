#!/usr/bin/env bash
# Round TU1: one fresh server of ~/bin/blowfish-NAME on the warm NQ store, then tu1_probe.py (ABAB windows during the build).
# usage: tu1_probe.sh NAME  (env HORIZON=1200, EXTRA=--idle)
set -uo pipefail
source ~/.pl_env
ARM=$1
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/tu1/probe-$ARM-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
mkdir -p $CACHE
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
export RUST_LOG=info BF_MEM_LOG_SECS=10
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/tu1}/store" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid
cd $H
taskset -c 6,7 uv run --group others python $P/tu1_probe.py $D --url http://127.0.0.1:$PORT --pid $PID --out $OUT/windows.jsonl --horizon ${HORIZON:-1200} ${EXTRA:-} 2>&1 | cut -c1-900 | tee $OUT/probe.log
$P/bf_serve.sh stop
echo $OUT
