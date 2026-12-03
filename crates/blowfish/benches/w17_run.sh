#!/usr/bin/env bash
# Round W17 load: one run of the W16 bulk load against a file store whose PUTs sleep (apply
# w16_put_delay.patch to bf-storage first; it is a measurement patch and is never committed).
# Usage: w17_run.sh BIN RUNDIR [CLIENTS]   env: BODIES (w16_gen.py output), INDEXING=false|true,
# RAY (Rayon threads), PUT_MS / PUT_MBPS (PUT model), UNB (max unindexed bytes; unset keeps the
# default, and indexing off lifts the limit), VERIFY=1 (dump answers with w17_verify.py).
# Keep BODIES and RUNDIR under .scratch/ and delete them when done.
set -uo pipefail
BIN=$1 RUN=$2 CL=${3:-16}; PORT=${PORT:-18200}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$RUN/store"
[ "${INDEXING:-false}" = false ] && UNB=${UNB:-1000000000000}
env BF_TRACE_STAGES=1 BF_BENCH_PUT_MS=${PUT_MS:-40} BF_BENCH_PUT_MBPS=${PUT_MBPS:-250} RAYON_NUM_THREADS=${RAY:-8} \
  ${UNB:+BF_MAX_UNINDEXED_BYTES=$UNB} TOKIO_WORKER_THREADS=4 BLOWFISH_CACHE_MEMORY_BYTES=4294967296 \
  nice -n 10 "$BIN" serve --listen "127.0.0.1:$PORT" --storage-url "file://$RUN/store" --indexing "${INDEXING:-false}" >"$RUN/server.out" 2>"$RUN/server.log" &
S=$!
echo $S > "$RUN/server.pid"
for _ in $(seq 100); do curl -sf "http://127.0.0.1:$PORT/metrics" >/dev/null && break; sleep 0.3; done
nice -n 10 uv run --with numpy python -B "$HERE/write_admission.py" "$BODIES" --trace "$RUN/requests.jsonl" \
  --port "$PORT" --namespace w2 --clients "$CL" --stages >"$RUN/load.json" 2>"$RUN/load.err"
grep VmHWM "/proc/$S/status" >"$RUN/rss.txt"
awk '{print "cpu_ticks_utime_stime", $14, $15}' /proc/$S/stat > "$RUN/cpu.txt"
[ -n "${VERIFY:-}" ] && python3 "$HERE/w17_verify.py" "$PORT" "$RUN/verify.json" "$BODIES"
curl -s -X POST "http://127.0.0.1:$PORT/v2/namespaces/w2/query" -H 'content-type: application/json' \
  -d '{"aggregate_by":{"n":["Count"]}}' >"$RUN/count.json"
curl -s "http://127.0.0.1:$PORT/metrics" > "$RUN/metrics.txt"
kill $S; wait $S 2>/dev/null
