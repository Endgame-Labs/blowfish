#!/bin/bash
# Round C54 A/B driver. Usage: ab.sh LABEL BINARY ARM RUNS [extra measure.py args]
# BM25=1 runs the cachecold or warm arm on the BM25 fixture too.
# Needs B (bucket) and R (region) in the environment, and measure.py + workloads in ~/out.
# ANN arms read the retained C5 10M layout; the idle arm reads the 1M MS MARCO BM25 fixture.
L=$1; BIN=$2; ARM=$3; RUNS=$4; shift 4
cd ~/out
if [ "$ARM" = idle ] || [ -n "$BM25" ]; then
  URL=s3://$B/tmp/msmarco-1m-v021/store; NS=msmarco; W=bm25-msmarco.json
else
  URL=s3://$B/tmp/c5/10m; NS=wikipedia-10m; W=ann-strong.json
fi
python3 measure.py --binary $BIN --url $URL --region $R --namespace $NS --workload $W --arm $ARM --runs $RUNS \
  --work ~/work-$L --out ~/out/$L-$ARM.json "$@" > ~/out/$L-$ARM.log 2>&1
