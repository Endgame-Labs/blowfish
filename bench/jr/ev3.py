import sys, numpy as np, fuse as F
sets=[(d,"dev") for d in sys.argv[1].split(",")]
for tag in ("plain","inst"):
    D={s:F.load(s[0],s[1],"s1",50,tag) for s in sets}
    for how,p in (("raw",None),("convex",0.5),("convex",0.4),("convex",0.6)):
        per={s:F.evaluate(*s,D[s],"noul",how,p) for s in sets}
        allv=np.concatenate([list(v.values()) for v in per.values()])
        print(f"{tag:6s} {how:7s} {p}", " ".join(f"{np.mean(list(v.values())):.4f}" for v in per.values()), f"| pooled {allv.mean():.4f}")
