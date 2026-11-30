#!/bin/bash
# Round C52: watch the server's own established S3 sockets while idle. usage: BIN=... STORE_URL=s3://bucket/prefix pool_watch.sh SECONDS [ENV=V...]
W=${WORK:-$PWD/work-pool}; rm -rf $W; mkdir -p $W/cache
cat > $W/storage.json <<J
{"url":"${STORE_URL:?set STORE_URL}","region":"${REGION:-us-west-2}","read_only":true,"cache":{"memory_bytes":4294967296,"disk_bytes":51539607552,"disk_dir":"$W/cache","block_size":4000,"max_coalesce_blocks":512,"coalesce_gap_blocks":0,"fetch_concurrency":512}}
J
env "${@:2}" MALLOC_ARENA_MAX=2 "${BIN:?set BIN to the server binary}" $W/storage.json 127.0.0.1:8499 > $W/log 2>&1 &
pid=$!; echo pid $pid
for i in $(seq 1 $(( $1 / 5 ))); do sleep 5; echo "t=$((i*5)) estab=$(sudo ss -tnp state established '( dport = :443 )' | grep -c "pid=$pid,")"; done
kill $pid; rm -rf $W
