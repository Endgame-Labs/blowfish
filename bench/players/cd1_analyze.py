"""CD1: per-arm tables from ~/results/SHAPE-*.jsonl: cd1_analyze.py SHAPE [SHAPE ...]"""
import collections, glob, json, os, statistics as st, sys
def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(len(xs) * p))]
for shape in sys.argv[1:]:
    arms = collections.defaultdict(list); dig = collections.defaultdict(set)
    for f in sorted(glob.glob(os.path.expanduser(f"~/results/{shape}-*.jsonl"))):
        arm = f.rsplit("-", 1)[1].split(".")[0]
        rows = [json.loads(l) for l in open(f) if l.startswith("{")]
        cold = [r for r in rows if r.get("pass") == "cold"]; warm = [r for r in rows if r.get("pass") == "warm"]
        d = [r["digest"] for r in rows if "digest" in r]
        if not d or len(cold) != 100: print("BAD", f); continue
        dig[arm].add(d[0]); ms = [r["ms"] for r in cold]; late = ms[40:]
        gets = [sum(v[0] for v in r["backend"].values()) for r in cold]
        arms[arm].append(dict(first=ms[0], late50=st.median(late), late90=pct(late, .9), cold50=st.median(ms),
            warm50=st.median(r["ms"] for r in warm), warm_total=sum(r["ms"] for r in warm),
            gets_first=gets[0], gets_all=sum(gets)))
    print(f"## {shape}  digests {({a: sorted(v) for a, v in dig.items()})}")
    for a, xs in sorted(arms.items()):
        f = [x["first"] for x in xs]
        print(f"{a:4s} n={len(xs)} first p50={st.median(f):.1f} p90={pct(f, .9):.1f} sorted={[round(v) for v in sorted(f)]}")
        print("     " + " ".join(f"{k}={st.median(x[k] for x in xs):.1f}" for k in xs[0] if k != "first"))
