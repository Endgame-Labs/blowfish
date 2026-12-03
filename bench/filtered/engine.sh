#!/usr/bin/env bash
# Start or stop one Docker engine for NB1 on the EC2 box. CPUs 0-5, 24 GiB memory and swap cap, data on NVMe.
# Usage: engine.sh start|stop qdrant|opensearch|paradedb
set -euo pipefail
cmd="$1"; eng="$2"; R=/mnt/nvme/run; mkdir -p $R
case "$cmd/$eng" in
  start/qdrant)
    docker run -d --name nb1-qdrant --cpuset-cpus 0-5 --memory 24g --memory-swap 24g -p 127.0.0.1:18110:6333 \
      -v $R/qdrant:/qdrant/storage qdrant/qdrant:v1.20.0 >/dev/null
    until curl -sf 127.0.0.1:18110/readyz >/dev/null; do sleep 1; done ;;
  start/opensearch)
    sudo sysctl -q -w vm.max_map_count=262144; mkdir -p $R/opensearch; sudo chown 1000:1000 $R/opensearch
    docker run -d --name nb1-opensearch --cpuset-cpus 0-5 --memory 24g --memory-swap 24g -p 127.0.0.1:18120:9200 \
      -e discovery.type=single-node -e DISABLE_SECURITY_PLUGIN=true -e DISABLE_INSTALL_DEMO_CONFIG=true \
      -e OPENSEARCH_JAVA_OPTS="-Xms12g -Xmx12g" --ulimit memlock=-1:-1 --ulimit nofile=65535:65535 \
      -v $R/opensearch:/usr/share/opensearch/data opensearchproject/opensearch:3 >/dev/null
    until curl -sf 127.0.0.1:18120/_cluster/health >/dev/null; do sleep 2; done ;;
  start/paradedb)
    docker run -d --name nb1-paradedb --cpuset-cpus 0-5 --memory 24g --memory-swap 24g --shm-size 8g \
      -p 127.0.0.1:18130:5432 -e POSTGRES_PASSWORD=nb1 -e POSTGRES_DB=nb1 -v $R/paradedb:/var/lib/postgresql \
      paradedb/paradedb:latest -c shared_buffers=8GB -c effective_cache_size=20GB -c work_mem=64MB \
      -c maintenance_work_mem=4GB -c max_parallel_workers=6 -c max_parallel_maintenance_workers=5 \
      -c max_worker_processes=12 -c max_wal_size=16GB -c checkpoint_timeout=30min >/dev/null
    until docker exec nb1-paradedb pg_isready -U postgres -d nb1 >/dev/null 2>&1; do sleep 1; done ;;
  stop/*) docker rm -f nb1-$eng >/dev/null 2>&1 || true; sudo rm -rf $R/$eng ;;
  *) echo "usage: engine.sh start|stop qdrant|opensearch|paradedb" >&2; exit 2 ;;
esac
echo "$cmd $eng ok"
