#!/usr/bin/env bash
# Round HY2: ABBA of two blowfish binaries on the NB2 hybrid store (loaded by pl3_hybrid.sh load; same prefix, opened by one
# server at a time), warm hybrid, vector, and BM25 at 1, 4, and 16 clients, eventual then strong, on one fresh server per arm.
# Usage: hy2_run.sh ARM1 BIN1 [ARM2 BIN2 ...]   (arms run in the order given; results append to ~/results/hy2.jsonl)
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; H="$HOME/src/bench/hybrid"; D=/mnt/nvme/data; OUT=$HOME/results/hy2.jsonl; mkdir -p "$HOME/results"
while [ $# -ge 2 ]; do
  arm=$1; bin=$2; shift 2
  "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  BF_KEEP_CACHE=1 BF_BIN=$bin "$P/bf_serve.sh" start 24 18100 hybrid
  ls -l --time-style=full-iso "$bin" >> "$HOME/results/hy2-bins.txt"
  cd "$H"
  for c in eventual strong; do
    HYB_CONSISTENCY=$c taskset -c 6,7 uv run --group others python ../players/hy2_drive.py $D --url http://127.0.0.1:18100 --arm "$arm" --out $OUT 2>&1 | tail -n 40
    echo "{\"arm\": \"$arm\", \"consistency\": \"$c\", \"status\": $(curl -s localhost:18100/_blowfish/v1/status)}" >> "$HOME/results/hy2-status.jsonl"
  done
  "$P/bf_serve.sh" stop
done
