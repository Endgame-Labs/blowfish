#!/usr/bin/env bash
# NB1: start one Docker engine on the EC2 box, load it, sweep it at matched recall, stop it and delete its data.
# Usage: run_engine.sh qdrant|opensearch|paradedb      Results append to $RES; logs go to /mnt/nvme/run/<engine>.log
set -uo pipefail
cd "$(dirname "$0")"; export PATH=$HOME/.local/bin:$PATH UV_PROJECT_ENVIRONMENT=/mnt/nvme/venv
eng="$1"; RES=${RES:-/mnt/nvme/run/results.jsonl}; D=/mnt/nvme/data
./engine.sh start $eng
case $eng in
  qdrant) A=(--url http://127.0.0.1:18110); KNOBS="16;32;64;128;256;512" ;;
  opensearch) A=(--url http://127.0.0.1:18120); KNOBS="16;32;64;128;256;512;1024" ;;
  paradedb) A=(--dsn postgresql://postgres:nb1@127.0.0.1:18130/nb1)
    KNOBS="40,20000;100,20000;200,20000;400,20000;800,20000;200,200000;800,200000;1600,1000000" ;;
esac
t0=$(date +%s)
uv run --group others python load.py $eng $D "${A[@]}" --namespace nb1 ${LOAD_ARGS:-} || { echo "LOAD FAILED"; exit 1; }
echo "load+index seconds: $(( $(date +%s) - t0 ))"
du -sh /mnt/nvme/run/$eng | tee /mnt/nvme/run/$eng.size
uv run --group others python measure.py $eng $D --tag "$eng" "${A[@]}" --namespace nb1 --knobs "$KNOBS" \
  --cpus 6,7 --mode sweep --out $RES
echo "measured"
./engine.sh stop $eng
