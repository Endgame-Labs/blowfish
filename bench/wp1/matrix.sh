#!/bin/bash
# Round WP1: alternate arms on one promoted server through the switch file, at each client count.
# Usage: matrix.sh OUT.jsonl ROUNDS "16 64 256" ARM [ARM...]   (ARM: old, or tick:<micros>)
# Needs SERVER_PID, SWITCH (the file the temporary switch reads), QUERIES, PORT, and DRIVE (drive.py) in the environment.
# Round r runs the arms forward when r is odd and reversed when it is even. Clients run on CLIENT_CPUS.
set -euo pipefail
out=$1; rounds=$2; clients=$3; shift 3
arms=("$@")
for r in $(seq 1 "$rounds"); do
  order=("${arms[@]}")
  if (( r % 2 == 0 )); then
    order=(); for ((i=${#arms[@]}-1; i>=0; i--)); do order+=("${arms[$i]}"); done
  fi
  for arm in "${order[@]}"; do
    echo "$arm" > "$SWITCH"; sleep 1
    for c in $clients; do
      taskset -c "${CLIENT_CPUS:-8-15}" uv run "$DRIVE" --port "$PORT" --queries "$QUERIES" --clients "$c" \
        --seconds "${SECONDS_PER:-20}" --warmup "${WARMUP:-5}" --server-pid "$SERVER_PID" --label "r$r-$arm" --out "$out"
    done
  done
done
