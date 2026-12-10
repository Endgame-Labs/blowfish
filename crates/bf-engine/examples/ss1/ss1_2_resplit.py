# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4"]
# ///
# Round SS1 (see docs/benchmarks.md). Run with `uv run ss1_2_resplit.py` from .scratch/ss1/ after c16_layout and ss1_plan.
import numpy as np, sys, json
rng=np.random.default_rng(1)
ent=[l.split('\t') for l in open('layout/tier0.entries.tsv')]
slab=np.array([int(e[0]) for e in ent]);rows=np.array([int(e[2]) for e in ent])
vs=np.array([int(e[3]) for e in ent],dtype=np.int64);ve=np.array([int(e[4]) for e in ent],dtype=np.int64)
C=np.memmap('layout/tier0.centers.f32',dtype='<f4',mode='r').reshape(len(ent),-1)
cen=np.load('slabcen.npy');S=len(cen)
D=((cen[:,None]-cen[None])**2).sum(2)
par=list(range(S))
def f(x):
    while par[x]!=x: par[x]=par[par[x]]; x=par[x]
    return x
for i in range(S):
    for j in range(i+1,S):
        if D[i,j]<0.005: par[f(i)]=f(j)
cell_of_slab=np.array([f(s) for s in range(S)])
cells={}
for s in range(S): cells.setdefault(cell_of_slab[s],[]).append(s)
N=len(ent)
leaf_cell=cell_of_slab[slab]
def kmeans(X,k,w=None,it=8,seed=0):
    r=np.random.default_rng(seed)
    c=X[r.choice(len(X),k,replace=False)].copy()
    for _ in range(it):
        d=(X**2).sum(1)[:,None]-2*X@c.T+(c**2).sum(1)[None]
        l=d.argmin(1)
        for j in range(k):
            m=l==j
            if m.any(): c[j]=X[m].mean(0)
    d=(X**2).sum(1)[:,None]-2*X@c.T+(c**2).sum(1)[None]
    return c,d
def chop(order,w,p):
    tot=w.sum();target=-(-tot//p);piece=np.zeros(len(order),int);filled=0;pc=0
    for i,l in enumerate(order):
        if filled>0 and filled+w[l]>target and pc+1<p: pc+=1;filled=0
        piece[l]=pc;filled+=w[l]
    return piece
def balanced(X,w,p):
    # balanced k-means: capacity-constrained greedy on rows
    c,d=kmeans(X,p)
    cap=int(np.ceil(w.sum()/p*1.03))
    for _ in range(4):
        # regret ordering
        sd=np.sort(d,1); reg=sd[:,1]-sd[:,0] if p>1 else sd[:,0]
        load=np.zeros(p,int);lab=np.zeros(len(X),int)
        for i in np.argsort(-reg):
            for j in np.argsort(d[i]):
                if load[j]+w[i]<=cap or load[j]==0: lab[i]=j;load[j]+=w[i];break
            else: j=load.argmin();lab[i]=j;load[j]+=w[i]
        for j in range(p):
            m=lab==j
            if m.any(): c[j]=X[m].mean(0)
        d=(X**2).sum(1)[:,None]-2*X@c.T+(c**2).sum(1)[None]
    return lab
B=slab.copy(); Cc=slab.copy()   # B: today's emulated (parent-group chop); C: balanced k-means
for ci,(cid,ss) in enumerate(cells.items()):
    p=len(ss)
    if p==1: continue
    idx=np.where(leaf_cell==cid)[0]
    X=np.asarray(C[idx]).astype(np.float32);w=rows[idx]
    # B: two-level: parents ~ sqrt(k), leaves in parent order, chop by rows
    k=len(idx);g=int(np.ceil(np.sqrt(k)))
    pc,d=kmeans(X,g,seed=7);par_lab=d.argmin(1)
    order=np.lexsort((np.arange(k),par_lab))
    pieceB=chop(order,w,p)
    pieceC=balanced(X,w,p)
    B[idx]=np.array(ss)[pieceB];Cc[idx]=np.array(ss)[pieceC]
    print(ci,p,k,'rows/piece B',np.bincount(pieceB,weights=w).astype(int).tolist(),'C',np.bincount(pieceC,weights=w).astype(int).tolist(),flush=True)
np.save('slabB.npy',B);np.save('slabC.npy',Cc);np.save('cellleaf.npy',leaf_cell)
