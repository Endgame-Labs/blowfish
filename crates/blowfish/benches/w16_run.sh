#!/usr/bin/env bash
# One run of the W16 local bulk load (Round W16): a file store whose PUTs sleep (apply
# w16_put_delay.patch to bf-storage first), 16 clients, then an identity check.
# Usage: w16_run.sh BIN RUNDIR [CLIENTS]   env: BODIES (w16_gen.py output), RAY (Rayon threads),
# PUT_MS / PUT_MBPS (PUT latency model), VERIFY=1 (dump answers for a cross-arm diff).
# Keep BODIES and RUNDIR under .scratch/ and delete them when done.
set -uo pipefail
BIN=$1 RUN=$2 CL=${3:-16}; PORT=${PORT:-18200}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN/store"
BF_TRACE_STAGES=1 BF_BENCH_PUT_MS=${PUT_MS:-40} BF_BENCH_PUT_MBPS=${PUT_MBPS:-250} RAYON_NUM_THREADS=${RAY:-8} \
  TOKIO_WORKER_THREADS=4 BLOWFISH_CACHE_MEMORY_BYTES=4294967296 \
  nice -n 10 "$BIN" serve --listen "127.0.0.1:$PORT" --storage-url "file://$RUN/store" >"$RUN/server.out" 2>"$RUN/server.log" &
S=$!
trap 'kill "$S" 2>/dev/null; wait "$S" 2>/dev/null' EXIT
for _ in $(seq 100); do curl -sf "http://127.0.0.1:$PORT/metrics" >/dev/null && break; sleep 0.3; done
nice -n 10 uv run --with numpy python -B "$HERE/write_admission.py" "$BODIES" --trace "$RUN/requests.jsonl" \
  --port "$PORT" --namespace w2 --clients "$CL" --stages >"$RUN/load.json" 2>"$RUN/load.err"
grep VmHWM "/proc/$S/status" >"$RUN/rss.txt"
curl -s -X POST "http://127.0.0.1:$PORT/v2/namespaces/w2/query" -H 'content-type: application/json' \
  -d '{"aggregate_by":{"n":["Count"]}}' >"$RUN/count.json"
if [ -n "${VERIFY:-}" ]; then python3 "$HERE/w16_verify.py" "$PORT" "$RUN/verify.json" "$BODIES"; fi
