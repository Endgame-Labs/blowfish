#!/usr/bin/env bash
# Round RG1, item 2b: a fresh server of ~/bin/blowfish-NAME (warm disk cache), then rg1_sat.py. usage: rg1_sat.sh NAME TAG
set -uo pipefail
source ~/.pl_env
ARM=$1; TAG=$2
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/rg1/$TAG-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/rg1}/hybrid" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid
cd $H
taskset -c 6,7 uv run --group others python $P/rg1_sat.py $D --url http://127.0.0.1:$PORT --pid $PID --label "$TAG" --out $HOME/results/rg1-sat.jsonl --max-seconds ${SAT_MAX:-1800} >> $OUT/drive.log 2>&1
grep -E "^VmHWM" /proc/$PID/status > $OUT/final.txt
$P/bf_serve.sh stop
echo DONE >> $OUT/drive.log
