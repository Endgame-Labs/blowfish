#!/usr/bin/env bash
# NB1 blowfish sweep on the EC2 box: for each nprobe, restart the server (pinned CPUs 0-5, 24 GiB), then run `full`
# for every filter with the clients on CPUs 6-7. Results append to $RES. The namespace must already be loaded and reclustered.
# Usage: run_blowfish.sh "4 8 16 32 64 128 256" [default]
set -uo pipefail
: "${NB1_BUCKET:?set NB1_BUCKET to the S3 bucket for the run}"
cd "$(dirname "$0")"; export PATH=$HOME/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/mnt/nvme/venv
RUN=/mnt/nvme/run/bf; RES=${RES:-/mnt/nvme/run/results.jsonl}; URL=s3://$NB1_BUCKET/tmp/nb1/bf
stop() { [ -f $RUN/server.pid ] && { kill "$(cat $RUN/server.pid)" 2>/dev/null; sleep 3; }; }
for np in $1 ${2:-}; do
  stop
  if [ "$np" = default ]; then ./serve_blowfish.sh $URL $RUN 18100; else ./serve_blowfish.sh $URL $RUN 18100 BLOWFISH_ANN_NPROBE=$np; fi
  uv run --group others python measure.py blowfish /mnt/nvme/data --tag "blowfish-nprobe-$np" --url http://127.0.0.1:18100 \
    --cpus 6,7 --mode full --out $RES
done
stop
