#!/usr/bin/env bash
# Run a command in a memory-capped cgroup scope (page cache included, swap off), pinned to CPUs.
# Usage: capped.sh MEM_GIB CPUS cmd args...   (the command runs as the calling user, in the foreground)
set -euo pipefail
mem=$1; cpus=$2; shift 2
SET=(); for v in $(compgen -e | grep -E "^(BM25_|LANCE_|NQ_|PL_|BLOWFISH_|BF_|RAYON_|AWS_)"); do SET+=("--setenv=$v"); done
exec sudo -E systemd-run --scope -q "${SET[@]}" ${UNIT:+--unit=$UNIT} -p MemoryMax=${mem}G -p MemorySwapMax=0 -- \
  sudo -u "$USER" -E env "PATH=$PATH" "HOME=$HOME" taskset -c "$cpus" "$@"
