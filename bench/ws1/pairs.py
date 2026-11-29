# /// script
# requires-python = ">=3.12"
# ///
"""Round WS1: alternate cold ID lookups between two builds of `ws1_tail`, one fresh process per sample.

    WS1_URL=s3://BUCKET/PREFIX uv run bench/ws1/pairs.py --base BIN_A --cand BIN_B --ns NS --pairs 20 \
        --cases eq0,eq1,eq4,eqall,in0,in1,in4,inall

Each pair runs both binaries on the same case, in alternating order (A B, then B A, ...). Prints p50 and p90
of each arm in ms, the ratio, and whether every reply digest matched across both arms and all samples.
"""
import argparse, os, statistics, subprocess, sys

P = argparse.ArgumentParser()
P.add_argument("--base", required=True)
P.add_argument("--cand", required=True)
P.add_argument("--ns", required=True)
P.add_argument("--pairs", type=int, default=20)
P.add_argument("--cases", default="eq0,eq1,eq4,eqall,in0,in1,in4,inall")
args = P.parse_args()


def run(binary: str, case: str) -> tuple[float, str, int, float]:
    out = subprocess.run([binary, "read", args.ns, case], capture_output=True, text=True, check=True, env=os.environ).stdout
    fields = dict(f.split("=") for f in out.split() if "=" in f)
    # With WS1_WARM=1 in the environment the binary repeats the lookup warm: its digest must match too.
    digest = fields["rows"] + fields.get("warm_rows", "")
    return float(fields["ms"]), digest, int(fields.get("gets", 0)), float(fields.get("warm_ms", 0))


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, round(q * (len(xs) - 1)))]


print(f"{'case':8} {'base p50':>9} {'base p90':>9} {'cand p50':>9} {'cand p90':>9} {'speedup':>8}  digests")
for case in args.cases.split(","):
    ms = {"base": [], "cand": []}
    gets = {"base": [], "cand": []}
    warm = {"base": [], "cand": []}
    digests = set()
    for i in range(args.pairs):
        order = [("base", args.base), ("cand", args.cand)]
        if i % 2:
            order.reverse()
        for arm, binary in order:
            t, d, g, w = run(binary, case)
            ms[arm].append(t)
            gets[arm].append(g)
            warm[arm].append(w)
            digests.add(d)
    b, c = ms["base"], ms["cand"]
    print(f"{case:8} {pct(b,.5):9.1f} {pct(b,.9):9.1f} {pct(c,.5):9.1f} {pct(c,.9):9.1f} {pct(b,.5)/pct(c,.5):7.2f}x  {'identical' if len(digests)==1 else 'DIFFER ' + str(digests)}"
          f"  gets {pct(gets['base'],.5)}->{pct(gets['cand'],.5)}  warm p50 {pct(warm['base'],.5):.1f}->{pct(warm['cand'],.5):.1f}", flush=True)
