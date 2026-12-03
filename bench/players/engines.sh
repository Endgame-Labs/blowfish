#!/usr/bin/env bash
# Start and stop the Docker engines for the PL1 round, pinned to CPUs 0-5 and memory-capped.
# Usage: engines.sh start|stop qdrant|opensearch|paradedb [MEM_GIB=24]   (data under $PL_DATA, default /mnt/nvme/run)
set -euo pipefail
cmd=$1; eng=$2; mem=${3:-24}
D=${PL_DATA:-/mnt/nvme/run}; CPUS=${PL_ENGINE_CPUS:-0-5}
case $cmd in
stop) docker rm -f "pl-$eng" >/dev/null 2>&1 || true; exit 0;;
start) ;;
*) echo "usage"; exit 2;;
esac
docker rm -f "pl-$eng" >/dev/null 2>&1 || true
mkdir -p "$D/$eng"
cap=(--cpuset-cpus "$CPUS" --memory "${mem}g" --memory-swap "${mem}g" --ulimit nofile=1048576:1048576)
case $eng in
qdrant)
  docker run -d --name pl-qdrant "${cap[@]}" -p 127.0.0.1:18110:6333 -v "$D/qdrant:/qdrant/storage" qdrant/qdrant:v1.20.0 >/dev/null
  until curl -sf http://127.0.0.1:18110/readyz >/dev/null; do sleep 1; done;;
opensearch)
  # Heap = half of the memory cap (at most 31 GiB), as the OpenSearch docs recommend; the other half is for the
  # native k-NN graphs and the page cache. The k-NN circuit breaker stays at its default.
  heap=$(( mem / 2 )); [ $heap -gt 31 ] && heap=31
  docker run -d --name pl-opensearch "${cap[@]}" -p 127.0.0.1:18120:9200 \
    -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true -e DISABLE_INSTALL_DEMO_CONFIG=true \
    -e OPENSEARCH_JAVA_OPTS="-Xms${heap}g -Xmx${heap}g" -e bootstrap.memory_lock=false \
    -e "cluster.routing.allocation.disk.threshold_enabled=false" \
    -v "$D/opensearch:/usr/share/opensearch/data" opensearchproject/opensearch:latest >/dev/null
  until curl -sf http://127.0.0.1:18120/_cluster/health >/dev/null; do sleep 2; done;;
paradedb)
  # Postgres tuning for a memory-resident vector index: shared_buffers a third of the cap, a large
  # maintenance_work_mem for the HNSW build, and 5 parallel maintenance workers (6 CPUs).
  sb=$(( mem / 3 )); mw=$(( mem / 4 )); [ $mw -gt 8 ] && mw=8
  docker run -d --name pl-paradedb "${cap[@]}" --shm-size 12g -p 127.0.0.1:18130:5432 -e POSTGRES_PASSWORD=pw \
    -v "$D/paradedb:/var/lib/postgresql" paradedb/paradedb:latest \
    -c shared_buffers=${sb}GB -c effective_cache_size=$(( mem * 3 / 4 ))GB -c maintenance_work_mem=${mw}GB -c work_mem=64MB \
    -c max_parallel_maintenance_workers=5 -c max_parallel_workers=6 -c max_worker_processes=12 \
    -c max_wal_size=16GB -c checkpoint_timeout=30min -c hnsw.iterative_scan=relaxed_order >/dev/null
  until docker exec pl-paradedb pg_isready -U postgres >/dev/null 2>&1; do sleep 1; done; sleep 3;;
esac
echo "$eng up"
