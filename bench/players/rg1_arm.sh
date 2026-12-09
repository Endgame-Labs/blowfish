#!/usr/bin/env bash
# Round RG1: one fresh server of binary ~/bin/blowfish-NAME on the NB2 hybrid store, two hybrid passes (rg1_drive.py):
#   "during": the 1,000-query heat pass starts the warm graph, then the measurement runs while the graph builds;
#   "steady": waits for the graph to finish (usable, no build, reserved gauge steady for 30 s), then measures again.
# Each pass: 1-client latency and 16-client q/s with id only and hydrated, plus server CPU and perf stat per query.
# usage: rg1_arm.sh NAME TAG      (the disk cache /mnt/nvme/cache-NAME is kept; wait 40 s after a stop for the single-writer lease)
set -uo pipefail
source ~/.pl_env
ARM=$1; TAG=${2:-$1}
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/rg1/$TAG-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
mkdir -p $CACHE
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
export BF_MEM_LOG_SECS=10
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/rg1}/hybrid" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid; ls -l $HOME/bin/blowfish-$ARM > $OUT/binary.txt
cd $H
run() { taskset -c 6,7 uv run --group others python $P/rg1_drive.py $D --url http://127.0.0.1:$PORT --pid $PID --label "$TAG" --perf --out $HOME/results/rg1.jsonl "$@" 2>&1 | cut -c1-600 >> $OUT/drive.log; }
run --phase during --heat
run --phase steady --wait-graph
{ grep -E "^(VmHWM|VmRSS)" /proc/$PID/status; curl -s localhost:$PORT/metrics | grep -E "^blowfish_graph_memory_bytes"; grep -h "calibration replayed" $OUT/serve.log | cut -c1-300; } > $OUT/final.txt
$P/bf_serve.sh stop
echo DONE >> $OUT/drive.log; echo $OUT > $HOME/results/last-out
