#!/usr/bin/env bash
# NQ warm sweep and memory-cap runs for one engine, on the PL1 box. Results append to $PL_OUT (default ~/results/nq.jsonl).
# Usage: run_nq.sh sweep ENGINE            recall/latency/throughput at several search settings, 24 GiB cap
#        run_nq.sh cap ENGINE SETTING      one setting at caps 16, 8, and 4 GiB (SETTING is nprobe, ef, ef_search, or probes:refine)
#        run_nq.sh once ENGINE SETTING MEM one setting at one cap (for reruns)
# Every engine's quality pass is at limit 10 (NQ_QUALITY_K=10), because Qdrant, OpenSearch, pgvector, and LanceDB search
# with max(ef, limit) candidates or rerank limit x refine candidates.
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; N="$HOME/src/bench/nq"; D=/mnt/nvme/data; R=/mnt/nvme/run
OUT=${PL_OUT:-$HOME/results/nq.jsonl}; mkdir -p "$(dirname "$OUT")" "$HOME/logs"
export NQ_QUALITY_K=10
cmd=$1; eng=$2

start() { # engine mem
  case $1 in
  blowfish) BF_KEEP_CACHE=${BF_KEEP_CACHE:-0} BF_ENV="BLOWFISH_ANN_NPROBE=${3:-64}" "$P/bf_serve.sh" start "$2" 18100 blowfish;;
  qdrant|opensearch|paradedb) "$P/engines.sh" start "$1" "$2";;
  lancedb) :;;
  esac
}
stop() { case $1 in blowfish) "$P/bf_serve.sh" stop;; lancedb) :;; *) "$P/engines.sh" stop "$1";; esac; }
url() { case $1 in blowfish) echo http://127.0.0.1:18100;; qdrant) echo http://127.0.0.1:18110;; opensearch) echo http://127.0.0.1:18120;; paradedb) echo postgresql://postgres:pw@127.0.0.1:18130/postgres;; esac; }
ns() { case $1 in paradedb|opensearch) echo nq;; *) echo nq;; esac; }
rss() { # peak memory of the engine's cgroup, in MiB
  case $1 in
  blowfish) systemctl show pl-blowfish.scope -p MemoryPeak --value 2>/dev/null | awk '{printf "%d", $1/1048576}';;
  lancedb) echo 0;;
  *) docker stats --no-stream --format '{{.MemUsage}}' "pl-$1" 2>/dev/null | cut -d/ -f1;;
  esac
}
settings() { case $1 in blowfish) echo 32 48 64 96 128;; qdrant) echo 32 64 128 256;; opensearch) echo 32 64 128 256 512;; paradedb) echo 32 64 128 256 512;; esac; }
measure() { # engine setting tag parts [mem]
  local e=$1 s=$2 tag=$3 parts=$4
  local envs=()
  case $e in
  blowfish) envs=(NQ_ENGINE=blowfish);;
  qdrant) envs=(NQ_ENGINE=qdrant QDRANT_EF=$s);;
  opensearch) envs=(NQ_ENGINE=opensearch OS_EF=$s);;
  paradedb) envs=(NQ_ENGINE=paradedb PG_EF=$s);;
  esac
  ( cd "$N" && env "${envs[@]}" taskset -c 6,7 uv run --group others python -I measure.py $D --base-url "$(url $e)" --namespace "$(ns $e)" \
      --tag "$tag" --cpus 6,7 --parts "$parts" --out "$OUT" 2>&1 | tail -1 )
}

case $cmd in
sweep)
  if [ "$eng" = lancedb ]; then
    "$P/capped.sh" 24 0-5 bash -c "cd $N && NQ_QUALITY_K=10 uv run --group others python -I lance.py measure $D $R/lance --probes 20,40,80,160 --refine 10,20 --quality-k 10 --out $HOME/results/nq-lance.jsonl" 2>&1 | tail -3
    exit 0
  fi
  for s in $(settings $eng); do
    stop $eng; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
    start $eng 24 $s || { echo "start failed"; continue; }
    # warm: one full pass of quality, then the timed parts
    measure $eng $s "$eng-setting$s-warmup" quality >/dev/null
    measure $eng $s "$eng-setting$s" quality,latency,throughput
    echo "peak mem $(rss $eng)"
  done
  stop $eng;;
once|cap)
  if [ "$cmd" = cap ]; then caps="16 8 4"; set -- "$cmd" "$eng" "$3"; else caps=$4; fi
  s=$3
  for m in $caps; do
    stop $eng; sleep 2; sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
    tag="$eng-cap${m}g-setting$s"
    if [ "$eng" = lancedb ]; then
      p=${s%%:*}; r=${s##*:}
      timeout 3000 "$P/capped.sh" "$m" 0-5 bash -c "cd $N && uv run --group others python -I lance.py measure $D $R/lance --probes $p --refine $r --quality-k 10 --out $HOME/results/nq-lance-cap$m.jsonl" 2>&1 | tail -2
      echo "{\"cap_gib\": $m, \"engine\": \"lancedb\", \"exit\": $?}" >> "$HOME/results/nq-cap-status.jsonl"
      continue
    fi
    if ! start $eng $m $s; then echo "{\"cap_gib\": $m, \"engine\": \"$eng\", \"status\": \"failed to start or load\"}" >> "$HOME/results/nq-cap-status.jsonl"; continue; fi
    # In a capped run the page cache is part of the cap: the warm-up pass loads what fits.
    out=$(timeout 3000 bash -c "$(declare -f measure url ns); N=$N D=$D OUT=$OUT; measure $eng $s $tag latency,throughput")
    echo "$out" | tail -1
    echo "{\"cap_gib\": $m, \"engine\": \"$eng\", \"tag\": \"$tag\", \"peak_mem\": \"$(rss $eng)\", \"oom\": \"$(docker inspect -f '{{.State.OOMKilled}}' pl-$eng 2>/dev/null)\"}" >> "$HOME/results/nq-cap-status.jsonl"
  done
  stop $eng;;
esac
