#!/usr/bin/env bash
# Round SF2: start both arms side by side (15 GiB each, ports 18101 and 18102) on one dataset and heat them together until each
# graph is usable. Usage: sf2_heat.sh nq|nb1
set -uo pipefail
source ~/.pl_env
P="$HOME/src/bench/players"; F="$HOME/src/bench/filtered"; mkdir -p "$HOME/logs"
case $1 in nq) D=/mnt/nvme/data; sub=store; ns=nq; filt=none;; nb1) D=/mnt/nvme/nb1; sub=nb1; ns=nb1; filt=mix;; esac
for arm in base cand; do "$P/sf2_serve.sh" stop $arm; done; sleep 2
sudo sh -c 'sync; echo 3 > /proc/sys/vm/drop_caches'
"$P/sf2_serve.sh" start base 18101 $sub 15
"$P/sf2_serve.sh" start cand 18102 $sub 15
for arm in base cand; do
  port=$([ $arm = base ] && echo 18101 || echo 18102)
  ( cd "$F" && taskset -c 6,7 uv run python heat.py $D --url http://127.0.0.1:$port --namespace $ns --filter $filt --clients 4 --minutes 35 > "$HOME/logs/heat-$1-$arm.log" 2>&1 ) &
done
wait
for arm in base cand; do
  port=$([ $arm = base ] && echo 18101 || echo 18102)
  echo "$arm: $(tail -n 1 "$HOME/logs/heat-$1-$arm.log" | cut -c1-260)"
  curl -s localhost:$port/_blowfish/v1/status | python3 -c 'import json,sys; d=json.load(sys.stdin)["hot_graphs"].get("'$ns'",{}); print("  graphs:", [{"usable": (g.get("calibration") or {}).get("usable"), "building": g.get("building")} for g in d.get("graphs",[])], "answered:", d.get("answered"))'
done
echo HEAT-DONE
