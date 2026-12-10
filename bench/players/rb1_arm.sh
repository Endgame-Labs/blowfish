#!/usr/bin/env bash
# Round RB1: one fresh server of binary ~/bin/blowfish-NAME on the warm NQ store (dense shape, gc1_drive.py), cold or warm,
# with a sampler of VmRSS/VmHWM and the range cache's per-class gauges and hit counters every 5 s.
# usage: rb1_arm.sh NAME TAG cold|warm   (cold: an empty disk cache; warm: a copy of /mnt/nvme/cache-warm-seed, a cache disk a previous
#        STORE=hybrid D=/mnt/nvme/hdata runs QM1's hybrid driver on the NB2 hybrid store (pl3_hybrid.sh load).
#        SAT=N drives 16 clients from the first request for N seconds instead of gc1_drive's two phases.
#        server filled and staged the exact-vector tails into; wait 40 s after a stop for the single-writer lease)
set -uo pipefail
source ~/.pl_env
ARM=$1; TAG=${2:-$1}; MODE=${3:-cold}
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=${D:-/mnt/nvme/data}
OUT=$HOME/results/rb1/$TAG-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
sudo rm -rf $CACHE
if [ "$MODE" = warm ]; then cp -a /mnt/nvme/cache-warm-seed $CACHE; else mkdir -p $CACHE; fi
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
export BF_MEM_LOG_SECS=10
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/rb1}/${STORE:-store}" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid; ls -l $HOME/bin/blowfish-$ARM > $OUT/binary.txt
( while kill -0 $PID 2>/dev/null; do
    echo "$(date +%s) $(grep -E '^(VmRSS|VmHWM|RssAnon)' /proc/$PID/status | tr -s ' \n' ' ') $(curl -s localhost:$PORT/metrics | grep -E '^blowfish_(graph_memory_bytes|decoded_cache_bytes|warm_exact_bytes|cache_bytes|cache_class_bytes|cache_class_blocks_total|ann_staging_total)' | sed 's/blowfish_//;s/ /=/' | tr '\n' ' ')" >> $OUT/samples.txt
    sleep 5; done ) &
SAMPLER=$!
cd $H
run() { taskset -c 6,7 uv run --group others python $P/gc1_drive.py $D --url http://127.0.0.1:$PORT --pid $PID --label "$TAG" --out $HOME/results/rb1.jsonl "$@" 2>&1 | cut -c1-600 >> $OUT/drive.log; }
if [ "${STORE:-store}" = hybrid ]; then
  taskset -c 6,7 uv run --group others python $P/qm1_drive.py $D --url http://127.0.0.1:$PORT --pid $PID --label "$TAG" --out $HOME/results/rb1-hybrid.jsonl 2>&1 | cut -c1-700 >> $OUT/drive.log
elif [ -n "${SAT:-}" ]; then
  taskset -c 6,7 uv run --group others python $P/rb1_sat.py $D --url http://127.0.0.1:$PORT --seconds $SAT 2>&1 | cut -c1-200 >> $OUT/drive.log
else
  run --phase during --heat
  run --phase steady --wait-graph
fi
{ grep -E "^(VmHWM|VmRSS)" /proc/$PID/status; curl -s localhost:$PORT/metrics | grep -E "^blowfish_(graph_memory_bytes|decoded_cache_bytes|warm_exact_bytes|cache_bytes|cache_class_bytes|cache_class_blocks_total|ann_staging_total)"; } > $OUT/final.txt
$P/bf_serve.sh stop; kill $SAMPLER 2>/dev/null
echo DONE >> $OUT/drive.log; echo $OUT > $HOME/results/last-out
