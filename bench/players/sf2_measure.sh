#!/usr/bin/env bash
# Round SF2: paired measurement of the two arms (base = origin/main v0.1.127, cand = this change) running side by side
# on ports 18101 (base) and 18102 (cand), each already heated until its graph is usable. The arms alternate for every
# configuration, so drift on the box hits both. The server's CPU time per query is read from /proc around each run.
# Usage: sf2_measure.sh nq|nb1      (results append to ~/results/sf2.jsonl)
set -uo pipefail
source ~/.pl_env
N="$HOME/src/bench/nq"; F="$HOME/src/bench/filtered"; OUT=$HOME/results/sf2.jsonl; mkdir -p "$HOME/results"
hz=$(getconf CLK_TCK)
declare -A PORT=([base]=18101 [cand]=18102)
ticks() { awk '{print $14+$15}' /proc/$(cat $HOME/run/$1.pid)/stat; }
cpu() { # tag arm ticks_before queries
  echo "{\"tag\": \"$1\", \"cpu_ms_per_query\": $(python3 -c "print(($(ticks $2)-$3)/$hz*1000/$4)")}" >> "$OUT"
}
typed() { echo "{\"tag\": \"$1\", \"typed\": \"$(curl -s localhost:${PORT[$2]}/metrics | grep -E '^blowfish_typed_queries_total' | tr '\n' ' ' | sed 's/"/\\"/g')\"}" >> "$OUT"; }
case $1 in
nq)
  D=/mnt/nvme/data; export NQ_QUALITY_K=10 NQ_ENGINE=blowfish NQ_CONSISTENCY=eventual
  for shape in id title title_text; do
    case $shape in id) inc='["id"]';; title) inc='["title"]';; title_text) inc='["title","text"]';; esac
    for clients in 1 16; do for rep in 1 2 3; do for arm in base cand; do
      tag="sf2-nq-$shape-c$clients-$arm-r$rep"; t0=$(ticks $arm)
      ( cd "$N" && NQ_INCLUDE="$inc" taskset -c 6,7 uv run python -I measure.py $D --base-url http://127.0.0.1:${PORT[$arm]} --namespace nq \
          --tag "$tag" --cpus 6,7 --parts throughput --clients $clients --out "$OUT" | tail -1 )
      cpu "$tag" $arm $t0 2000
    done; done; done
    for arm in base cand; do
      tag="sf2-nq-$shape-latency-$arm"; t0=$(ticks $arm)
      ( cd "$N" && NQ_INCLUDE="$inc" taskset -c 6,7 uv run python -I measure.py $D --base-url http://127.0.0.1:${PORT[$arm]} --namespace nq \
          --tag "$tag" --cpus 6,7 --parts latency --out "$OUT" | tail -1 )
      cpu "$tag" $arm $t0 2000
      typed "$tag" $arm
    done
  done;;
nb1)
  D=/mnt/nvme/nb1; export NB1_CONSISTENCY=eventual
  for shape in id lang bucket_lang; do
    case $shape in id) inc='["id"]';; lang) inc='["lang"]';; bucket_lang) inc='["bucket","lang"]';; esac
    for rep in 1 2 3; do for f in bucket_lt50 lang_de len50 bucket_lt10 all; do for arm in base cand; do
      tag="sf2-nb1-$shape-$f-$arm-r$rep"; t0=$(ticks $arm)
      ( cd "$F" && NB1_INCLUDE="$inc" taskset -c 6,7 uv run --group others python measure.py blowfish $D --tag "$tag" \
          --url http://127.0.0.1:${PORT[$arm]} --namespace nb1 --cpus 6,7 --mode full --filters $f --out "$OUT" 2>&1 | tail -1 | cut -c1-250 )
      cpu "$tag" $arm $t0 3000
      typed "$tag" $arm
    done; done; done
  done;;
esac
echo MEASURE-DONE
