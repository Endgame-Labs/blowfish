#!/usr/bin/env bash
# Round BM8: ABBA of two blowfish binaries on the NB2 hybrid store (loaded by pl3_hybrid.sh load; opened by one server at a
# time). Per arm: a fresh server (OS cache dropped, disk cache kept), then bm8_drive.py for each consistency in $CONSISTENCY
# (default "eventual strong") over $SHAPES (default "bm25:10,bm25:50,hybrid,boost:10"), at 1, 4, and 16 clients.
# Usage: bm8_run.sh ARM1 BIN1 [ARM2 BIN2 ...]   (arms run in the order given; results append to ~/results/bm8.jsonl)
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; H="$HOME/src/bench/hybrid"; D=/mnt/nvme/data; OUT=$HOME/results/bm8.jsonl; mkdir -p "$HOME/results"
while [ $# -ge 2 ]; do
  arm=$1; bin=$2; shift 2
  "$P/bf_serve.sh" stop; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
  BF_KEEP_CACHE=1 BF_BIN=$bin "$P/bf_serve.sh" start 24 18100 hybrid
  ls -l --time-style=full-iso "$bin" >> "$HOME/results/bm8-bins.txt"
  cd "$H"
  for c in ${CONSISTENCY:-eventual strong}; do
    HYB_CONSISTENCY=$c taskset -c 6,7 uv run --group others python ../players/bm8_drive.py $D --url http://127.0.0.1:18100 --arm "$arm" --out $OUT \
      --shapes "${SHAPES:-bm25:10,bm25:50,hybrid,boost:10}" 2>&1 | tail -n 40
  done
  "$P/bf_serve.sh" stop
done
