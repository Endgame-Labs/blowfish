#!/usr/bin/env bash
# Wait until blowfish has no recluster running for 60 seconds in a row and its indexing is up to date.
# Usage: wait_idle.sh [PORT=18100] [NAMESPACE=nq]
P=${1:-18100}; NS=${2:-nq}; ok=0
while [ $ok -lt 6 ]; do
  r=$(curl -s "localhost:$P/metrics" | awk '/^blowfish_recluster_running /{print $2}')
  s=$(curl -s "localhost:$P/v1/namespaces/$NS/metadata" | grep -o '"status":"[a-z-]*"')
  if [ -z "$r" ] || [ "${r%.*}" = 0 ] && [ "$s" = '"status":"up-to-date"' ]; then ok=$((ok+1)); else ok=0; fi
  sleep 10
done
curl -s "localhost:$P/metrics" | grep '^blowfish_recluster_builds_total'
