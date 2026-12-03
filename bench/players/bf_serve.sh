#!/usr/bin/env bash
# Start (or stop) blowfish on the PL1 box: release binary, defaults, a real S3 prefix, an NVMe disk cache, CPUs 0-5,
# in a memory-capped cgroup scope named pl-blowfish.
# Usage: bf_serve.sh start MEM_GIB [PORT=18100] [PREFIX=blowfish]   (env: PL_BUCKET, PL_PREFIX; extra BLOWFISH_* env passes through)
#        bf_serve.sh stop
# The cache directory is wiped on each start unless BF_KEEP_CACHE=1.
set -euo pipefail
P="$(cd "$(dirname "$0")" && pwd)"
if [ "$1" = stop ]; then sudo systemctl stop pl-blowfish.scope 2>/dev/null || true; exit 0; fi
mem=$2; port=${3:-18100}; sub=${4:-blowfish}
bin=${BF_BIN:-$HOME/src/target/release/blowfish}
[ "${BF_KEEP_CACHE:-0}" = 1 ] || { sudo rm -rf /mnt/nvme/bfcache; mkdir -p /mnt/nvme/bfcache; }
mkdir -p "$HOME/logs"
UNIT=pl-blowfish nohup "$P/capped.sh" "$mem" 0-5 env ${BF_ENV:-X=1} "$bin" serve --listen "127.0.0.1:$port" \
  --storage-url "s3://$PL_BUCKET/${PL_PREFIX:-tmp/pl1}/$sub" --storage-region us-west-2 --cache-disk-dir /mnt/nvme/bfcache \
  > "$HOME/logs/blowfish-serve.log" 2>&1 &
until curl -s -o /dev/null "http://127.0.0.1:$port/"; do sleep 1; done
echo "blowfish up on $port"
