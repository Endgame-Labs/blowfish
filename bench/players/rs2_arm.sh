#!/usr/bin/env bash
# Round RS2: one server run of the four PL3 shapes (bm25, vector, hybrid, boost) on the NB2 hybrid store, sampling RSS from
# /proc/PID/smaps_rollup every 5 s and the cache gauges after each shape. Needs ~/.pl_env (PL_BUCKET, PL_PREFIX) and a store
# loaded by pl3_hybrid.sh. Binaries are ~/bin/blowfish-NAME; each name keeps its own disk cache (/mnt/nvme/cache-NAME).
# usage: rs2_arm.sh NAME cold|warm [SHAPES]   (cold empties that name's disk cache first; warm keeps it)
set -uo pipefail
source ~/.pl_env
ARM=$1; MODE=$2; SHAPES=${3:-bm25,vector,hybrid,boost}
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/$ARM-$MODE-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM
PORT=18100
$P/bf_serve.sh stop; sleep 2
if [ $MODE = cold ]; then sudo rm -rf /mnt/nvme/cache-$ARM; fi
mkdir -p $CACHE
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
export BF_MEM_LOG_SECS=10
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/rs2}/hybrid" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
pid() { for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then echo $p; return; fi; done; }
PID=$(pid); echo $PID > $OUT/pid
ls -l $HOME/bin/blowfish-$ARM > $OUT/binary.txt
( while kill -0 $PID 2>/dev/null; do echo "$(date +%s) $(awk '/^(Rss|Anonymous):/{printf "%s=%s ", $1, $2}' /proc/$PID/smaps_rollup)" >> $OUT/rss-samples.txt; sleep 5; done ) &
SAMP=$!
snap() { # label
  sleep 20
  { echo "== $1 $(date +%s)"; awk '/^(Rss|Anonymous|Pss_File|Rss_File|Private_Dirty):/' /proc/$PID/smaps_rollup; grep -E "^(VmHWM|VmRSS)" /proc/$PID/status
    curl -s localhost:$PORT/metrics | grep -E "^(blowfish_cache_bytes|blowfish_decoded_cache_bytes|blowfish_graph_memory_bytes|blowfish_warm_exact_bytes|blowfish_alloc_bytes|blowfish_dbg_|blowfish_ann_staging_released)"
    curl -s localhost:$PORT/_blowfish/v1/status | head -c 600; echo; } >> $OUT/snaps.txt
}
snap start
cd $H
for s in ${SHAPES//,/ }; do
  taskset -c 6,7 uv run --group others python measure.py $D --engine blowfish --url http://127.0.0.1:$PORT --ns nq \
    --tag "$ARM-$MODE" --shapes $s --quality-n 1000 --no-leg100 --rss-cgroup $CG --out $OUT/measure.jsonl 2>&1 | cut -c1-400 >> $OUT/measure.log
  snap $s
done
kill $SAMP 2>/dev/null
echo "VmHWM at end: $(grep VmHWM /proc/$PID/status)" >> $OUT/snaps.txt
$P/bf_serve.sh stop
echo DONE >> $OUT/measure.log
echo $OUT > $HOME/results/last-out
