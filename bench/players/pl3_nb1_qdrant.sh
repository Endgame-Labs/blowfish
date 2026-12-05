#!/usr/bin/env bash
# Round PL3: Qdrant on NB1 (1M multilingual vectors with filters), same box and harness as pl3_nb1.sh. Qdrant 1.20.0 in
# Docker (CPUs 0-5, 24 GiB), NB1's settings (m 16, ef_construct 100). The sweep picks the cheapest hnsw_ef that reaches
# recall 0.95 and 0.99 per filter, then measures latency and throughput there. Results append to ~/results/pl3-nb1-qdrant.jsonl.
set -uo pipefail
export PATH=$HOME/.local/bin:$PATH PL_DATA=/mnt/nvme/run-nb1
P="$HOME/src/bench/players"; F="$HOME/src/bench/filtered"; D=${DATA:-/mnt/nvme/nb1}; cd "$F"
"$P/engines.sh" start qdrant 24
t=$(date +%s)
taskset -c 6,7 uv run --group others python load.py qdrant $D --url http://127.0.0.1:18110 --namespace nb1 || { echo LOAD FAILED; exit 1; }
echo "qdrant nb1 load+index $(( $(date +%s) - t )) s" >> ~/results/pl3-load-times.txt
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
taskset -c 6,7 uv run --group others python measure.py qdrant $D --tag pl3-nb1-qdrant --url http://127.0.0.1:18110 --namespace nb1 \
  --knobs "16;32;64;128;256" --cpus 6,7 --mode sweep --out $HOME/results/pl3-nb1-qdrant.jsonl
"$P/engines.sh" stop qdrant; sudo rm -rf $PL_DATA
