#!/bin/bash
# Round C49: S3 latency of the manifest GET against the WAL listings, one fresh process per sample.
# Usage: WS1_URL=s3://bucket/prefix WS1_REGION=us-west-2 probe.sh BIN NS MANIFEST_KEY SAMPLES
set -euo pipefail
bin=$1; ns=$2; key=$3; n=$4
for mode in seq par; do
  echo "== $mode"
  for _ in $(seq "$n"); do "$bin" probe "$ns" "$mode" "$key"; done | python3 -I -c '
import sys
rows=[dict(f.split("=") for f in l.split()) for l in sys.stdin]
for k in rows[0]:
    xs=sorted(float(r[k]) for r in rows)
    print(f"{k:12} p50 {xs[len(xs)//2]:6.1f}  p90 {xs[int(len(xs)*.9)]:6.1f}")'
done
