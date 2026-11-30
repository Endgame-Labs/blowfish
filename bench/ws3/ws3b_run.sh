#!/bin/bash
# Round WS3b on the measurement host. Needs WS3_BASE (s3://bucket/prefix) and the binaries in $BIN/{base,ws3,cand}.
# Usage: ws3b_run.sh build | pairs | load | stale
set -euo pipefail
BIN=${BIN:-$HOME/bin}; export WS3_REGION=${WS3_REGION:-us-west-2}
here=$(cd "$(dirname "$0")" && pwd)
case "$1" in
build)
  WS3_URL=$WS3_BASE/mix $BIN/cand build mix 300000 256
  aws s3 sync --quiet $WS3_BASE/mix $WS3_BASE/mix32
  WS3_URL=$WS3_BASE/mix32 $BIN/cand tail mix 32 256 ;;
pairs)  # the 20 cold pairs: base v0.1.95 against the candidate (and WS3 as is, for attribution)
  for other in cand ws3; do
    echo "== base vs $other"; WS3_WARM=5 uv run $here/pairs.py --base $BIN/base --cand $BIN/$other --pairs 20 \
      --cases mix32:mix:ann,mix32:mix:annf,mix32:mix:bm1,mix32:mix:bm3,mix:mix:ann,mix:mix:annf,mix:mix:bm1,mix:mix:bm3
  done ;;
stale)  # snapshot cold, blocks warm: every open is cold (retention 2 ms), the repeat finds the blocks cached
  for other in cand ws3; do
    echo "== base vs $other (WS3_STALE)"; WS3_STALE=1 WS3_WARM=7 uv run $here/pairs.py --base $BIN/base --cand $BIN/$other --pairs 20 \
      --cases mix32:mix:ann,mix32:mix:annf,mix32:mix:bm3
  done ;;
load)   # 16 concurrent cold strong clients (16 engines in one process: keep each one's idle pool small)
  ulimit -n 65536; export BF_WARM_CONNECTIONS=${BF_WARM_CONNECTIONS:-16}
  for case in ann annf bm3; do for round in 1 2 3; do
    for arm in base cand base cand; do
      echo -n "$case $arm "; WS3_URL=$WS3_BASE/mix32 $BIN/$arm load mix $case 16 6
    done; done; done ;;
esac
