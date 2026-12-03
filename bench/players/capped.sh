#!/usr/bin/env bash
# Run a command in a memory-capped cgroup scope (page cache included, swap off), pinned to CPUs.
# Usage: capped.sh MEM_GIB CPUS cmd args...   (the command runs as the calling user, in the foreground)
set -euo pipefail
mem=$1; cpus=$2; shift 2
exec sudo systemd-run --scope -q ${UNIT:+--unit=$UNIT} -p MemoryMax=${mem}G -p MemorySwapMax=0 -- \
  sudo -u "$USER" -E env "PATH=$PATH" taskset -c "$cpus" "$@"
