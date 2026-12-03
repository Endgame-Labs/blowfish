#!/usr/bin/env bash
# Upsert latency per engine (68 rows, 300 sequential writes). Results append to ~/results/upsert.jsonl.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; OUT=$HOME/results/upsert.jsonl; cd "$P"
U="uv run --project $HOME/src/bench/nq --group others python -I upsert.py"
for e in "$@"; do
  echo "== $e"
  sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  case $e in
  blowfish) ./bf_serve.sh start 24 18100 blowfish-upsert; BF_URL=http://127.0.0.1:18100 taskset -c 6,7 $U blowfish --tag "$e" --out "$OUT"; ./bf_serve.sh stop;;
  qdrant) ./engines.sh start qdrant 24; QDRANT_URL=http://127.0.0.1:18110 taskset -c 6,7 $U qdrant --tag "$e" --out "$OUT"; ./engines.sh stop qdrant;;
  opensearch) export PL_DATA=/mnt/nvme/run-os-upsert; ./engines.sh start opensearch 24; OS_URL=http://127.0.0.1:18120 taskset -c 6,7 $U opensearch --tag "$e" --out "$OUT"; ./engines.sh stop opensearch; sudo rm -rf /mnt/nvme/run-os-upsert; unset PL_DATA;;
  paradedb) ./engines.sh start paradedb 24; PG_DSN=postgresql://postgres:pw@127.0.0.1:18130/postgres taskset -c 6,7 $U paradedb --tag "$e" --out "$OUT"; ./engines.sh stop paradedb;;
  lancedb) LANCE_DB=/mnt/nvme/run/lance-upsert ./capped.sh 24 0-5 $U lancedb --tag "$e" --out "$OUT";;
  esac
done
