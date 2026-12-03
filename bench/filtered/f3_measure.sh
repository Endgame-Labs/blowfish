#!/usr/bin/env bash
# Round F3: measure NB1 filters against the running server (port 18100) at the current tuning file.
# Usage: f3_measure.sh TAG [FILTERS]    (FILTERS: comma list of NB1 filter names; default the six; "all" is unfiltered)
# Needs NB1_CONSISTENCY=eventual in the environment for the F2 and F3 numbers. Results append to $RES.
set -uo pipefail
cd "$(dirname "$0")"; export PATH=$HOME/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=${VENV:-/mnt/nvme/venv}
RES=${RES:-/mnt/nvme/run/results-f3.jsonl}
uv run --group others python measure.py blowfish "${DATA:-/mnt/nvme/data}" --tag "$1" --url http://127.0.0.1:18100 \
  --cpus 6,7 --mode full --out "$RES" ${2:+--filters "$2"}
