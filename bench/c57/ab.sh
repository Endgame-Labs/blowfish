#!/bin/bash
# Round C57 paired driver, run on the benchmark host. Needs B (bucket) and R (region) in the environment,
# measure.py and ann-strong.json (bench/scale/data) in ~/out, and two binaries: baseline and candidate.
# Usage: ab.sh BASELINE CANDIDATE   (production cache settings; 3 pairs at 16 clients, 2 at 1 client)
cd ~/out
one() { # TAG BIN CLIENTS RUNS [extra measure.py args]
  tag=$1; bin=$2; clients=$3; runs=$4; shift 4
  python3 measure.py --binary "$bin" --url "s3://$B/tmp/c5/10m" --region "$R" --namespace wikipedia-10m \
    --workload ann-strong.json --arm conc --runs "$runs" --clients "$clients" --work ~/work-m \
    --out ~/out/$tag-c$clients.json "$@" > ~/out/$tag-c$clients.log 2>&1
}
P="--block-size 262144 --coalesce 32"   # the production defaults; omit for the harness's 4000-byte blocks
for r in 1 2 3; do one A$r "$1" 16 96 $P; one B$r "$2" 16 96 $P; done
for r in 1 2; do one A$r "$1" 1 32 $P; one B$r "$2" 1 32 $P; done
