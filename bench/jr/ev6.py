import numpy as np, fuse as F
sets=[(d,"dev") for d in ("scifact","nfcorpus","fiqa","quora")]
for q in ("s1","v4","s2","s3","s4","s5","s6","s7"):
    D={s:F.load(*s,q) for s in sets}
    for how,p in (("raw",None),("convex",0.5)):
        per={s:F.evaluate(*s,D[s],"noul",how,p) for s in sets}
        allv=np.concatenate([list(v.values()) for v in per.values()])
        print(f"{q} {how:7s}"," ".join(f"{np.mean(list(v.values())):.4f}" for v in per.values()),f"| pooled {allv.mean():.4f}")
