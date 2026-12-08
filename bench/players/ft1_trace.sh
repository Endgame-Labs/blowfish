#!/bin/bash
# FT1: one fresh cold cb1_cold process with BF_TRACE_READS and BF_TRACE_STAGES; needs PL_BUCKET and a store at tmp/ft1/hybrid (see docs/benchmarks.md, Round FT1).
# trace1.sh ARM SHAPE COUNT OUTPREFIX : one fresh cold cb1_cold with read + stage tracing
arm=$1; shape=$2; n=$3; out=$4
cache=/mnt/nvme/cache-trace; rm -rf $cache; mkdir -p $cache
python3 - <<P
import json,os
json.dump({"url":f"s3://{os.environ['PL_BUCKET']}/tmp/ft1/hybrid","region":"us-west-2","read_only":True,"cache":{"memory_bytes":1<<30,"disk_bytes":16<<30,"disk_dir":"$cache"}},open("/mnt/nvme/storage.json","w"))
P
BF_TRACE_READS=1 BF_TRACE_STAGES=1 taskset -c 0-5 /mnt/nvme/bin/cb1_cold-$arm /mnt/nvme/storage.json /mnt/nvme/bodies.json $shape $n > $out.out 2> $out.err
echo done $(wc -l < $out.err)
