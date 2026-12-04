#!/usr/bin/env bash
# MX1: start/stop one arm's server. mx_serve.sh start ARM PORT MEM_GIB | stop ARM   (env passes BLOWFISH_*; cache wiped unless KEEP=1)
set -euo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"
if [ "$1" = stop ]; then sudo systemctl stop "mx-$2.scope" 2>/dev/null || true; rm -f "$HOME/run/$2.pid"; exit 0; fi
arm=$2; port=$3; mem=$4; bin="$HOME/bin/blowfish-$arm"
[ "${KEEP:-0}" = 1 ] || { sudo rm -rf "/mnt/nvme/cache-$arm"; }
mkdir -p "/mnt/nvme/cache-$arm"
export BLOWFISH_ANN_NPROBE=48
UNIT="mx-$arm" nohup "$P/capped.sh" "$mem" 0-5 "$bin" serve --listen "127.0.0.1:$port" \
  --storage-url "s3://$PL_BUCKET/tmp/mx1/store" --storage-region us-west-2 --cache-disk-dir "/mnt/nvme/cache-$arm" \
  > "$HOME/logs/serve-$arm.log" 2>&1 &
until curl -s -o /dev/null "http://127.0.0.1:$port/"; do sleep 1; done
for p in $(cat "/sys/fs/cgroup/system.slice/mx-$arm.scope/cgroup.procs"); do
  [ "$(readlink /proc/$p/exe)" = "$(readlink -f "$bin")" ] && echo $p > "$HOME/run/$arm.pid"
done
echo "$arm up on $port, pid $(cat $HOME/run/$arm.pid)"
