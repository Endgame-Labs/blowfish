#!/bin/bash
# Round C56 A/B driver. Usage: ab.sh LABEL BINARY ARM RUNS WORKLOAD(ann|bm25) [extra measure.py args]
# Needs B (bucket) and R (region) in the environment, and measure.py + workloads in ~/out.
# BF_EXACT_JOIN=0 in the environment (pass it as --env BF_EXACT_JOIN=0) turns the join off.
L=$1; BIN=$2; ARM=$3; RUNS=$4; WL=$5; shift 5
cd ~/out
if [ "$WL" = bm25 ]; then
  URL=s3://$B/tmp/msmarco-1m-v021/store; NS=msmarco; W=bm25-msmarco.json
else
  URL=s3://$B/tmp/c5/10m; NS=wikipedia-10m; W=ann-strong.json
fi
python3 measure.py --binary $BIN --url $URL --region $R --namespace $NS --workload $W --arm $ARM --runs $RUNS \
  --work ~/work-$L --out ~/out/$L-$ARM-$WL.json "$@" > ~/out/$L-$ARM-$WL.log 2>&1
