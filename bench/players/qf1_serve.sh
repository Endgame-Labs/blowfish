#!/usr/bin/env bash
# Round QF1 (from SF2): start or stop one arm's server. Usage: qf1_serve.sh start ARM PORT SUB MEM_GIB | stop ARM
#   ARM base|cand picks the binary ~/bin/blowfish-ARM and the prefix s3://$PL_BUCKET/tmp/qf1/ARM/SUB. Defaults (multi_writer),
#   BLOWFISH_ANN_NPROBE=48, CPUs 0-5, a memory-capped scope, its own disk cache. The server's PID is written to ~/run/ARM.pid.
set -euo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; mkdir -p "$HOME/run" "$HOME/logs"
if [ "$1" = stop ]; then sudo systemctl stop "qf1-$2.scope" 2>/dev/null || true; rm -f "$HOME/run/$2.pid"; exit 0; fi
arm=$2; port=$3; sub=$4; mem=$5; bin="$HOME/bin/blowfish-$arm"
mkdir -p "/mnt/nvme/cache-$arm-$sub"
export BLOWFISH_ANN_NPROBE=48
UNIT="qf1-$arm" nohup "$P/capped.sh" "$mem" 0-5 "$bin" serve --listen "127.0.0.1:$port" \
  --storage-url "s3://$PL_BUCKET/tmp/qf1/$arm/$sub" --storage-region us-west-2 --cache-disk-dir "/mnt/nvme/cache-$arm-$sub" \
  > "$HOME/logs/serve-$arm.log" 2>&1 &
until curl -s -o /dev/null "http://127.0.0.1:$port/"; do sleep 1; done
for p in $(cat "/sys/fs/cgroup/system.slice/qf1-$arm.scope/cgroup.procs"); do
  [ "$(readlink /proc/$p/exe)" = "$(readlink -f "$bin")" ] && echo $p > "$HOME/run/$arm.pid"
done
echo "$arm up on $port, pid $(cat $HOME/run/$arm.pid)"
