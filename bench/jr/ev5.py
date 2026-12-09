import numpy as np, fuse as F, common as C
sets=[(d,"dev") for d in ("scifact","nfcorpus","fiqa")]
for n in (20,30,50):
    for how,p in (("raw",None),("convex",0.5)):
        allv=[]
        for s in sets:
            d=F.load(*s,"s1"); t={}
            for q,r in d.items():
                k=min(n,len(r["ids"])); t[q]={"ids":r["ids"][:k],"empty":r["empty"],"answers":r["answers"][:k]}
            allv+=list(F.evaluate(*s,t,"noul",how,p).values())
        print(n,how,round(float(np.mean(allv)),4))
