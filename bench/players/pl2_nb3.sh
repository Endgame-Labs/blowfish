#!/usr/bin/env bash
# Round PL2, row 4: NB3 (10,000 tenants) on blowfish, the paced run NB3 reported: 30 queries per second for 20 minutes,
# a 5-minute settle after the load. Uses bench/tenants/tenants.py with the data from its prepare.py.
# Results append to ~/results/pl2-nb3.jsonl.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; T="$HOME/src/bench/tenants"; DATA=${DATA:-/mnt/nvme/nb3data}; OUT=$HOME/results/pl2-nb3.jsonl
mkdir -p "$HOME/results"
BF_KEEP_CACHE=0 "$P/bf_serve.sh" start 24 18100 nb3
PID=$(pgrep -x blowfish | head -1); echo "server pid $PID"
cd "$T"
taskset -c 6,7 uv run python tenants.py http --url http://127.0.0.1:18100 --opt metrics=http://127.0.0.1:18100/metrics --opt settle_cap=300 \
  --pid "$PID" --data "$DATA" --out "$OUT" --tag pl2_blowfish_paced --rate 30 --duration 1200 "${@}"
"$P/bf_serve.sh" stop
