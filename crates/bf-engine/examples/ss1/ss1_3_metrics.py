# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4"]
# ///
# Round SS1 (see docs/benchmarks.md). Run with `uv run ss1_3_metrics.py` from .scratch/ss1/ after c16_layout and ss1_plan.
import numpy as np
ent=[l.split('\t') for l in open('layout/tier0.entries.tsv')]
slab=np.array([int(e[0]) for e in ent]);rows=np.array([int(e[2]) for e in ent])
vs=np.array([int(e[3]) for e in ent],dtype=np.int64);ve=np.array([int(e[4]) for e in ent],dtype=np.int64)
lc=np.load('cellleaf.npy');B=np.load('slabB.npy');Cc=np.load('slabC.npy')
C=np.memmap('layout/tier0.centers.f32',dtype='<f4',mode='r').reshape(len(ent),-1)
plan=[np.array(l.split(),int) for l in open('plan.txt')]
def pct(a): a=np.array(a);return f"{np.median(a):.1f} / {np.percentile(a,90):.1f}"
print('scan set size',pct([len(p) for p in plan]))
print('cells touched scan',pct([len(set(lc[p])) for p in plan]),'top72',pct([len(set(lc[p[:72]])) for p in plan]))
print('cells touched top16',pct([len(set(lc[p[:16]])) for p in plan]))
for name,L in (('A actual',slab),('B emulated today',B),('C balanced kmeans',Cc)):
    for top in (3200,72,16):
        print(name,'slabs touched top',top,pct([len(set(L[p[:top]])) for p in plan]))
# span: emulate NN tour per slab (for B, C, and A) and measure per-slab span of top72 leaves
def tours(L):
    off=np.zeros(len(L),np.int64)
    for s in np.unique(L):
        idx=np.where(L==s)[0]
        X=np.asarray(C[idx]).astype(np.float32)
        sq=(X**2).sum(1);Dm=sq[:,None]-2*X@X.T+sq[None]
        n=len(idx);vis=np.zeros(n,bool);cur=int(np.argmin(((X-X.mean(0))**2).sum(1)));order=[]
        for _ in range(n):
            vis[cur]=True;order.append(cur)
            d=Dm[cur].copy();d[vis]=np.inf
            cur=int(d.argmin())
        sz=(ve-vs)[idx]
        o=np.zeros(n,np.int64);acc=0
        for i in order: o[i]=acc;acc+=sz[i]
        off[idx]=o
    return off
GiB=1<<30
res={}
for name,L,off in (('A actual',slab,vs),('A tour-emulated',slab,None),('B emulated today',B,None),('C balanced kmeans',Cc,None)):
    if off is None: off=tours(L)
    sz=ve-vs
    spans=[];sums=[]
    for p in plan:
        t=p[:72];tot=0
        for s in set(L[t]):
            m=t[L[t]==s]
            tot+=(off[m]+sz[m]).max()-off[m].min()
        sums.append(tot/GiB)
    print(name,'summed per-slab span GiB top72',pct(sums))
