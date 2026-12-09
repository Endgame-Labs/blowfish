import sys, numpy as np, fuse as F
sets=[(d,"dev") for d in sys.argv[1].split(",")]
D={s:{q:F.load(s[0],s[1],q) for q in ("s1","g4","c4","m3")} for s in sets}
def row(name, fn):
    per={s:fn(s) for s in sets}
    allv=np.concatenate([list(v.values()) for v in per.values()])
    print(f"{name:34s}", " ".join(f"{np.mean(list(v.values())):.4f}" for v in per.values()), f"| pooled {allv.mean():.4f} meanofsets {np.mean([np.mean(list(v.values())) for v in per.values()]):.4f}")
    return per
row("first stage", lambda s: F.first_stage(s[0],s[1],list(D[s]["s1"])))
for q,k in (("s1","noul"),("g4","score"),("c4","choice"),("m3","mean")):
    row(f"{q} raw",lambda s: F.evaluate(*s,D[s][q],k))
row("s1+g4 mean", lambda s: F.evaluate(*s,[D[s]["s1"],D[s]["g4"]],None,kinds=["noul","score"]))
row("g4+c4", lambda s: F.evaluate(*s,[D[s]["g4"],D[s]["c4"]],None,kinds=["score","choice"]))
row("s1+g4+m3", lambda s: F.evaluate(*s,[D[s]["s1"],D[s]["g4"],D[s]["m3"]],None,kinds=["noul","score","mean"]))
for q,k in (("s1","noul"),("g4","score")):
    for how,ps in (("tb",[0.01,0.05,0.1,0.25]),("convex",[0.5,0.7,0.8,0.9]),("rrf",[10,30,60]),("logit",[0.5,0.7,0.8])):
        for p in ps: row(f"{q} {how} {p}",lambda s: F.evaluate(*s,D[s][q],k,how,p))
