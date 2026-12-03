#!/usr/bin/env bash
# Start blowfish for NB1 on the EC2 box, pinned to CPUs 0-5 in a 24 GiB cgroup. Prints the PID file path.
# Usage: serve_blowfish.sh S3_URL RUN_DIR PORT [VAR=value ...]    (settings go in as BLOWFISH_* variables)
set -euo pipefail
URL="$1"; RUN="$2"; PORT="$3"; shift 3
mkdir -p "$RUN/cache"
sudo systemd-run --scope --quiet --uid="$(id -u)" --gid="$(id -g)" -p MemoryMax=24G -p MemorySwapMax=0 \
  taskset -c 0-5 env AWS_REGION=us-west-2 BLOWFISH_STORAGE_REGION=us-west-2 \
  BLOWFISH_CACHE_DISK_DIR="$RUN/cache" BLOWFISH_CACHE_DISK_BYTES=$((100*2**30)) \
  BLOWFISH_METRICS_LISTEN=127.0.0.1:$((PORT+1)) "$@" \
  "${BF_BIN:-/mnt/nvme/target/release/blowfish}" serve --listen "127.0.0.1:$PORT" --storage-url "$URL" \
  > "$RUN/server.log" 2>&1 &
echo $! > "$RUN/server.pid"
for i in $(seq 1 120); do curl -sf "http://127.0.0.1:$PORT/" >/dev/null 2>&1 && exit 0; sleep 1; done
echo "server did not come up" >&2; tail -5 "$RUN/server.log" >&2; exit 1
