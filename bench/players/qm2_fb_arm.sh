#!/usr/bin/env bash
# Round QM2 fallback run: one fresh server of ~/bin/blowfish-NAME on a COPY of the store (s3 prefix hybrid-fb: the run upserts into it),
# then qm2_fallback.py (heat, wait for a graph, then dense latency while 130,000 rows are re-upserted and a graph rebuilds).
# usage: qm2_fb_arm.sh NAME TAG [cold|warm]
set -uo pipefail
source ~/.pl_env
ARM=$1; TAG=${2:-$1}; MODE=${3:-warm}
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
OUT=$HOME/results/qm1/$TAG-$(date +%H%M%S); mkdir -p $OUT
CACHE=/mnt/nvme/cache-$ARM; PORT=18100
$P/bf_serve.sh stop; sleep 40
# cold: an empty disk cache. warm: a copy of the seed (/mnt/nvme/cache-warm-seed), a disk cache a previous server filled and
# staged the ANN exact-vector tails into, so each warm arm starts from the same bytes.
sudo rm -rf $CACHE
if [ "$MODE" = warm ]; then cp -a /mnt/nvme/cache-warm-seed $CACHE; else mkdir -p $CACHE; fi
sudo sh -c "sync; echo 3 > /proc/sys/vm/drop_caches"
export BF_MEM_LOG_SECS=10
if [ "${HEAP:-0}" = 1 ]; then mkdir -p $OUT/heap; export _RJEM_MALLOC_CONF=prof:true,lg_prof_sample:19 BF_HEAP_DUMP_DIR=$OUT/heap BF_HEAP_DUMP_SECS=60; fi
UNIT=pl-blowfish nohup $P/capped.sh 24 0-5 "$HOME/bin/blowfish-$ARM" serve --listen 127.0.0.1:$PORT \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/qm1}/hybrid-fb" --storage-region us-west-2 --cache-disk-dir $CACHE > $OUT/serve.log 2>&1 &
until curl -s -o /dev/null http://127.0.0.1:$PORT/; do sleep 1; done
CG=/sys/fs/cgroup/system.slice/pl-blowfish.scope
PID=; for p in $(cat $CG/cgroup.procs); do if grep -q "^blowfish-" /proc/$p/comm 2>/dev/null; then PID=$p; fi; done
echo $PID > $OUT/pid; ls -l $HOME/bin/blowfish-$ARM > $OUT/binary.txt
( while kill -0 $PID 2>/dev/null; do
    echo "$(date +%s) $(grep -E '^(VmRSS|VmHWM|RssAnon)' /proc/$PID/status | tr -s ' \n' ' ') $(curl -s localhost:$PORT/metrics | grep -E '^blowfish_(graph_memory_bytes|decoded_cache_bytes|warm_exact_bytes|alloc_bytes|cache_bytes|ann_compiled_queries_total|warm_exact_lookups_total|query_requests_total\{kind="ann"\})' | sed 's/blowfish_//;s/ /=/' | tr '\n' ' ')" >> $OUT/samples.txt
    sleep 5; done ) &
SAMPLER=$!
cd $H
taskset -c 6,7 uv run --group others python $P/qm2_fallback.py $D --url http://127.0.0.1:$PORT --pid $PID --label "$TAG" --out $HOME/results/qm2-fallback.jsonl 2>&1 | cut -c1-700 >> $OUT/drive.log
{ grep -E "^(VmHWM|VmRSS)" /proc/$PID/status; curl -s localhost:$PORT/metrics | grep -E "^blowfish_(graph_memory_bytes|decoded_cache_bytes|warm_exact_bytes|alloc_bytes)"; } > $OUT/final.txt
$P/bf_serve.sh stop; kill $SAMPLER 2>/dev/null
echo DONE >> $OUT/drive.log; echo $OUT > $HOME/results/last-out
