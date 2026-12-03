#!/usr/bin/env bash
# Run one engine through the NB3 phases on the EC2 box (see README.md). Usage: run.sh ENGINE [harness options]
# ENGINE: blowfish | qdrant | qdrant_single | lancedb_local | lancedb_s3 | opensearch | opensearch_single |
#         paradedb | paradedb_single | s3vectors
# Engines are pinned to CPUs 0-5 and capped at 24 GiB; the harness is pinned to CPUs 6-7. Needs: DATA (default
# /nvme/data), RUNS (default /nvme/runs), BUCKET (S3 bucket for blowfish and lancedb_s3), AWS_REGION.
set -uo pipefail
E="$1"; shift
DATA=${DATA:-/nvme/data}; RUNS=${RUNS:-/nvme/runs}; D="$RUNS/$E"; OUT="$RUNS/results.jsonl"
export PATH=$HOME/.local/bin:$PATH
HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$D"; rm -rf "${D:?}"/*
H() { (cd "$HERE" && taskset -c 6,7 uv run python tenants.py "$@" --data "$DATA" --out "$OUT" --tag "$E"); }
docker_wait() { for i in $(seq 1 120); do curl -sf "$1" >/dev/null 2>&1 && return 0; sleep 2; done; echo "engine did not start" >&2; return 1; }
case "$E" in
blowfish)
  S3="s3://${BUCKET}/tmp/nb3/bf-$$"
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 0-5 \
    /nvme/target/release/blowfish serve --listen 127.0.0.1:18100 --metrics-listen 127.0.0.1:18101 \
    --storage-url "$S3" --storage-region "${AWS_REGION:-us-west-2}" --cache-disk-dir "$D/cache" > "$D/server.log" 2>&1 &
  SP=$!; sleep 5; docker_wait http://127.0.0.1:18101/metrics
  PID=$(pgrep -P $SP -n || echo $SP); ps -o pid,args -p "$PID" | tail -1 | cut -c1-80
  H http --url http://127.0.0.1:18100 --opt metrics=http://127.0.0.1:18101/metrics --pid "$PID" "$@"
  kill $PID; wait $SP 2>/dev/null
  aws s3 rm "$S3/" --recursive --quiet ;;
qdrant|qdrant_single)
  docker run -d --name nb3-qdrant --cpuset-cpus 0-5 --memory 24g --memory-swap 24g -p 127.0.0.1:18110:6333 \
    -v "$D/storage:/qdrant/storage" qdrant/qdrant:v1.20.0 >/dev/null
  docker_wait http://127.0.0.1:18110/collections
  H "$E" --url http://127.0.0.1:18110 --container nb3-qdrant --prefix nb3- "$@"
  docker rm -f nb3-qdrant >/dev/null ;;
lancedb_local|lancedb_s3)
  if [ "$E" = lancedb_s3 ]; then URI="s3://${BUCKET}/tmp/nb3/lance-$$"; else URI="$D/db"; fi
  # in process: the engine shares the harness's CPUs 0-5 budget; run it unpinned inside a 24 GiB scope
  systemd-run --user --scope -q -p MemoryMax=24G -p MemorySwapMax=0 taskset -c 0-7 \
    bash -c "cd $HERE && uv run python tenants.py lancedb --url $URI --data $DATA --out $OUT --tag $E --pid self $*"
  [ "$E" = lancedb_s3 ] && aws s3 rm "$URI/" --recursive --quiet ;;
opensearch|opensearch_single)
  mkdir -p "$D/data"; sudo chown 1000:1000 "$D/data"
  docker run -d --name nb3-os --cpuset-cpus 0-5 --memory 24g --memory-swap 24g -p 127.0.0.1:18120:9200 \
    -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true -e DISABLE_INSTALL_DEMO_CONFIG=true \
    -e OPENSEARCH_JAVA_OPTS="-Xms12g -Xmx12g" -e cluster.routing.allocation.disk.threshold_enabled=false \
    -v "$D/data:/usr/share/opensearch/data" opensearchproject/opensearch:3 >/dev/null
  docker_wait http://127.0.0.1:18120/_cluster/health
  H "${E}" --url http://127.0.0.1:18120 --container nb3-os --prefix nb3- "$@"
  docker rm -f nb3-os >/dev/null; sudo rm -rf "$D/data" ;;
paradedb|paradedb_single)
  mkdir -p "$D/pg"
  docker run -d --name nb3-pg --shm-size 8g --cpuset-cpus 0-5 --memory 24g --memory-swap 24g --shm-size 8g -p 127.0.0.1:18130:5432 \
    -e POSTGRES_PASSWORD=nb3 -v "$D/pg:/var/lib/postgresql" paradedb/paradedb:latest \
    -c shared_buffers=8GB -c work_mem=64MB -c maintenance_work_mem=4GB -c max_parallel_workers=6 \
    -c max_parallel_maintenance_workers=6 -c max_worker_processes=16 -c max_connections=200 \
    -c max_locks_per_transaction=1024 -c effective_cache_size=16GB >/dev/null
  for i in $(seq 1 60); do docker exec nb3-pg pg_isready -U postgres >/dev/null 2>&1 && break; sleep 2; done
  H "${E}" --url "postgresql://postgres:nb3@127.0.0.1:18130/postgres" --container nb3-pg --prefix nb3- "$@"
  docker rm -f nb3-pg >/dev/null; sudo rm -rf "$D/pg" ;;
s3vectors)
  H s3vectors --url blowfish-s3v-nb3 "$@" ;;
esac
