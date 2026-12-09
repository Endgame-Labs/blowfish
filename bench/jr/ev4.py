import sys, numpy as np, fuse as F
sets=[(d,"dev") for d in sys.argv[1].split(",")]
for m in ("voyage_rerank-3","zeroentropy_zerank-2","cohere_rerank-v3.5","voyage_rerank-3-lite"):
    n=f"tpuf-{m}-dense-d50"
    for how,p in (("raw",None),("convex",0.5),("convex",0.4),("convex",0.6),("rrf",10)):
        per={s:F.evaluate_tpuf(*s,n,how,p) for s in sets}
        allv=np.concatenate([list(v.values()) for v in per.values()])
        print(f"{m:22s} {how:7s} {p}"," ".join(f"{np.mean(list(v.values())):.4f}" for v in per.values()),f"| pooled {allv.mean():.4f}")
