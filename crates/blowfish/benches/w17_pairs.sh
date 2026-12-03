#!/usr/bin/env bash
# Round W17: w17_pairs.sh LABEL INDEXING N alternates arms `base` and `new` (binaries in $WORK/bin/),
# N pairs, 16 clients, and prints one line per run. Env: WORK (under .scratch/), BODIES.
set -uo pipefail
L=$1 IDX=$2 N=$3; H=$(cd "$(dirname "$0")" && pwd); D=${WORK:?set WORK to a directory under .scratch/ holding bin/base, bin/new}
for i in $(seq $N); do
  for arm in base new; do
    R=$D/r_${L}_${arm}$i
    INDEXING=$IDX BODIES=${BODIES:?} timeout 900 $H/w17_run.sh $D/bin/$arm $R 16
    python3 - "$R" "$arm" <<'PY'
import json,sys
r,arm=sys.argv[1:]
l=open(r+'/load.json').read().splitlines()
a=json.loads(l[0]); b=json.loads(l[1])
st=b['stages']
cpu=open(r+'/cpu.txt').read().split()
print(arm, f"rows/s {a['acknowledged_rows_per_s']:.0f} p50 {a['write_p50_ms']:.0f} p90 {a['write_p90_ms']:.0f}",
  "ser %.0f comp %.0f replay %.0f put %.0f"%tuple(st[k]['mean_ms'] for k in ['wal.serialize','wal.compress','commit.replay','wal.payload_put']),
  open(r+'/rss.txt').read().split()[1], "cpu_s", (int(cpu[1])+int(cpu[2]))/100, open(r+'/count.json').read()[:30], flush=True)
PY
    rm -rf $R/store
  done
done
