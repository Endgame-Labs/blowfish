#!/usr/bin/env bash
# One paired-arm run of the full NQ bulk load against a fresh S3 prefix (Round W11).
# Usage: w11_run.sh BIN RUNDIR BUCKET PREFIX [BODIES]
# Needs: uv, aws CLI (instance profile), prepared bodies (w11_prepare.py), write_admission.py's
# neighbours under BENCH (default /mnt/nvme/bench). Writes RUNDIR/{server.log,load.json,probe.jsonl,summary.json}.
set -euo pipefail
BIN=$1 RUN=$2 BUCKET=$3 PREFIX=$4 BODIES=${5:-/mnt/nvme/bodies}
BENCH=${BENCH:-/mnt/nvme/bench}
PORT=${PORT:-18100}
mkdir -p "$RUN"
export PATH=$HOME/.local/bin:$PATH AWS_REGION=${AWS_REGION:-us-west-2}
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
TOKIO_WORKER_THREADS=${TOKIO_WORKER_THREADS:-4} RAYON_NUM_THREADS=${RAYON_NUM_THREADS:-4} BLOWFISH_CACHE_MEMORY_BYTES=4294967296 \
  nice -n 19 "$BIN" serve --listen "127.0.0.1:$PORT" --storage-url "s3://$BUCKET/$PREFIX" >"$RUN/server.out" 2>"$RUN/server.log" &
SERVER=$!
echo $SERVER >"$RUN/server.pid"
cleanup() { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; }
trap 'cleanup; aws s3 rm "s3://$BUCKET/$PREFIX/" --recursive --only-show-errors || true' EXIT
for _ in $(seq 100); do curl -sf "http://127.0.0.1:$PORT/metrics" >/dev/null && break; sleep 0.3; done
rm -f "$RUN/stop"
python3 "$BENCH/crates/blowfish/benches/w11_probe.py" "$RUN/probe.jsonl" "$RUN/stop" --port "$PORT" --after "$RUN/requests.jsonl" &
PROBE=$!
# W13: ANN queries while the load runs (QUERIES=0 turns them off), and the answer dump after it
# (AFTER=1 keeps the dump when QUERIES=0, for a load that must not be disturbed).
CORPUS=${CORPUS:-/mnt/nvme/corpus.f16}
if [ "${QUERIES:-1}" = 1 ]; then
  python3 "$BENCH/crates/blowfish/benches/w13_queries.py" during "$RUN/during.jsonl" "$RUN/stop" "$CORPUS" --port "$PORT" &
  QUERIER=$!
fi
# W12b: sample RSS and the unindexed tail once a second.
python3 "$BENCH/crates/blowfish/benches/w12b_sample.py" "$RUN/samples.jsonl" "$RUN/stop" "$SERVER" --port "$PORT" --tail-every "${TAIL_EVERY:-0}" &
SAMPLER=$!
nice -n 19 uv run python -B "$BENCH/crates/blowfish/benches/write_admission.py" "$BODIES" \
  --trace "$RUN/requests.jsonl" --port "$PORT" --namespace w2 --clients "${CLIENTS:-4}" --stages >"$RUN/load.json"
touch "$RUN/stop"; wait "$PROBE"; wait "$SAMPLER" || true; wait "${QUERIER:-}" || true
grep VmHWM /proc/$SERVER/status >"$RUN/rss.txt"
cat "$RUN/load.json" | python3 -c 'import json,sys; d=json.loads(sys.stdin.read().splitlines()[-1]); print(json.dumps({k:d[k] for k in ("writes","retries","latency_ms")}))'
# Strong count of every row (loaded rows plus acknowledged probes).
curl -s -X POST "http://127.0.0.1:$PORT/v2/namespaces/w2/query" -H 'content-type: application/json' \
  -d '{"aggregate_by":{"n":["Count"]}}' >"$RUN/count.json"
cat "$RUN/count.json"; echo
curl -s "http://127.0.0.1:$PORT/metrics" >"$RUN/metrics.txt"
if [ "${QUERIES:-1}" = 1 ] || [ "${AFTER:-0}" = 1 ]; then python3 "$BENCH/crates/blowfish/benches/w13_queries.py" after "$RUN/after.json" "$CORPUS" --port "$PORT"; fi
