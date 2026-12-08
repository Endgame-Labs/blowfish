set -ex
export PATH=$HOME/.local/bin:$HOME/.cargo/bin:$PATH
export PL_PREFIX=tmp/hp1   # PL_BUCKET comes from the environment
P=$HOME/src/bench/players; H=$HOME/src/bench/hybrid; D=/mnt/nvme/data
cd $H
BF_BIN=/mnt/nvme/bin/blowfish-ctl BF_KEEP_CACHE=0 $P/bf_serve.sh start 24 18100 hybrid
t=$(date +%s); taskset -c 6,7 uv run --group others python load.py $D --url http://127.0.0.1:18100 --ns nq 2>&1 | tail -3
echo load $(($(date +%s)-t)) s
$P/wait_idle.sh 18100 nq
curl -s localhost:18100/v1/namespaces/nq/metadata | head -c 600
$P/bf_serve.sh stop
uv run python -I cold_latency.py gen $D /mnt/nvme/bodies.json
echo load-done
