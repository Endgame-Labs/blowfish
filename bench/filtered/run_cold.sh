#!/usr/bin/env bash
# NB1 cold-from-S3 runs on the EC2 box. For every filter: a fresh process, an empty OS page cache and local disk cache,
# then the first 50 queries one at a time (measure.py --mode cold: p50, p90, first query, bytes received per query).
# Usage: run_cold.sh blowfish|lancedb [BLOWFISH_VAR=value ...]
set -uo pipefail
: "${NB1_BUCKET:?set NB1_BUCKET to the S3 bucket for the run}"
cd "$(dirname "$0")"; export PATH=$HOME/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/mnt/nvme/venv AWS_REGION=us-west-2
eng="$1"; shift
RUN=/mnt/nvme/run/bf; RES=${RES:-/mnt/nvme/run/results.jsonl}; B=s3://$NB1_BUCKET/tmp/nb1
drop() { sync; echo 3 | sudo tee /proc/sys/vm/drop_caches >/dev/null; }
for f in len50 lang_de bucket_lt50 bucket_lt10 bucket_eq7 de_bucket_lt50; do
  if [ "$eng" = blowfish ]; then
    [ -f $RUN/server.pid ] && { kill "$(cat $RUN/server.pid)" 2>/dev/null; sleep 3; }
    rm -rf $RUN/cache; drop
    ./serve_blowfish.sh $B/bf $RUN 18100 "$@"
    r0=$(curl -s 127.0.0.1:18101/metrics | grep '^blowfish_object_store_bytes_total' | awk '{s+=$2} END{print s+0}')
    uv run --group others python measure.py blowfish /mnt/nvme/data --tag blowfish-cold --url http://127.0.0.1:18100 \
      --cpus 6,7 --mode cold --filters $f --out $RES
    r1=$(curl -s 127.0.0.1:18101/metrics | grep '^blowfish_object_store_bytes_total' | awk '{s+=$2} END{print s+0}')
    echo "{\"engine\":\"blowfish\",\"tag\":\"blowfish-cold\",\"filter\":\"$f\",\"mode\":\"cold-s3-metric\",\"object_store_bytes_per_query\":$(( (r1-r0)/50 ))}" | tee -a $RES
  else
    drop
    uv run --group others python measure.py lancedb /mnt/nvme/data --tag lancedb-cold-s3 --uri $B/lance --namespace nb1 \
      --knobs "${LANCE_KNOB:-50,10}" --cpus 6,7 --mode cold --filters $f --out $RES
  fi
done
[ "$eng" = blowfish ] && { kill "$(cat $RUN/server.pid)" 2>/dev/null; }
