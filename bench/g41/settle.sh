#!/bin/bash
# usage: settle.sh RUN_DIR BINARY   (RUN_DIR holds fixture/store; makes RUN_DIR/store-settled)
# Clones the frozen store (APFS copy-on-write), starts one idle server with indexing on until its log has been
# quiet for 90 seconds (the store settles with compactions on first start), then stops it.
set -euo pipefail
RUN=$(cd "$1" && pwd); BIN=$(cd "$(dirname "$2")" && pwd)/$(basename "$2")
rm -rf "$RUN/store-settled"; cp -cR "$RUN/fixture/store" "$RUN/store-settled"; mkdir -p "$RUN/tmp"
cat > "$RUN/settle.toml" <<TOML
listen = "127.0.0.1:18443"
require_auth = false
[engine]
indexing = true
ann_nprobe = 64
[storage]
url = "file://$RUN/store-settled"
[storage.cache]
memory_bytes = 4294967296
disk_bytes = 0
block_size = 4000
max_coalesce_blocks = 512
fetch_concurrency = 512
TOML
RAYON_NUM_THREADS=8 TMPDIR="$RUN/tmp" "$BIN" serve --config "$RUN/settle.toml" > "$RUN/settle.log" 2>&1 &
PID=$!; echo $PID > "$RUN/settle.pid"
sleep 20
last=$(wc -c < "$RUN/settle.log"); quiet=0
while [ $quiet -lt 90 ]; do
  sleep 5; now=$(wc -c < "$RUN/settle.log")
  if [ "$now" = "$last" ]; then quiet=$((quiet+5)); else quiet=0; last=$now; fi
done
kill $PID; wait $PID 2>/dev/null || true
echo settled; tail -3 "$RUN/settle.log" | cut -c1-200
