import sys, numpy as np, fuse as F
sets=[(d,"dev") for d in sys.argv[1].split(",")]
D={s:{q:F.load(s[0],s[1],q) for q in ("s1","g4","c4","m3")} for s in sets}
def row(name, fn):
    per={s:fn(s) for s in sets}
    allv=np.concatenate([list(v.values()) for v in per.values()])
    print(f"{name:30s}", " ".join(f"{np.mean(list(v.values())):.4f}" for v in per.values()), f"| pooled {allv.mean():.4f}")
for name,ks,kk in (("s1",["s1"],["noul"]),("s1+g4",["s1","g4"],["noul","score"]),("s1+g4+m3",["s1","g4","m3"],["noul","score","mean"]),("g4",["g4"],["score"])):
    for w in (0.2,0.3,0.4,0.5,0.6):
        row(f"{name} convex {w}",lambda s: F.evaluate(*s,[D[s][k] for k in ks],None,"convex",w,kinds=kk))
