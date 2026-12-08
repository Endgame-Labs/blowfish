import glob, json, statistics as st, sys, collections
def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(len(xs) * p))]
for shape in sys.argv[1:]:
    arms = collections.defaultdict(list); dig = collections.defaultdict(set)
    for f in sorted(glob.glob(f"/home/ubuntu/results/{shape}-*.jsonl")):
        arm = f.rsplit("-", 1)[1].split(".")[0]
        rows = [json.loads(l) for l in open(f) if l.startswith("{")]
        cold = [r for r in rows if r.get("pass") == "cold"]; warm = [r for r in rows if r.get("pass") == "warm"]
        d = [r["digest"] for r in rows if "digest" in r]
        if not d or len(cold) != 100: print("BAD", f); continue
        dig[arm].add(d[0])
        ms = [r["ms"] for r in cold]; late = ms[40:]
        gets = [sum(v[0] for v in r["backend"].values()) for r in cold]
        byts = [sum(v[1] for v in r["backend"].values()) for r in cold]
        arms[arm].append(dict(first=ms[0], first10=sum(ms[:10]), late50=st.median(late), late90=pct(late, .9),
            cold50=st.median(ms), cold90=pct(ms, .9), warm50=st.median([r["ms"] for r in warm]), warm90=pct([r["ms"] for r in warm], .9),
            gets_first=gets[0], gets_all=sum(gets), mb_all=sum(byts) / 1e6, gets_late=sum(gets[40:])))
    print(shape, "digests", {a: sorted(v) for a, v in dig.items()})
    res = {}
    for a, xs in arms.items():
        res[a] = {k: st.median(x[k] for x in xs) for k in xs[0]}
        print(f"  {a:5s} n={len(xs)} " + " ".join(f"{k}={v:.1f}" for k, v in res[a].items()))
    if "ctl" in res and "cand" in res:
        print("  ratio ctl/cand " + " ".join(f"{k}={res['ctl'][k]/res['cand'][k]:.3f}" for k in res["ctl"] if res["cand"][k]))
