# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy==2.5.4"]
# ///
# Round SS1 (see docs/benchmarks.md). Run with `uv run ss1_1_slab_centroids.py` from .scratch/ss1/ after c16_layout and ss1_plan.
import numpy as np
ent=[l.split('\t') for l in open('layout/tier0.entries.tsv')]
slab=np.array([int(e[0]) for e in ent]);rows=np.array([int(e[2]) for e in ent])
C=np.memmap('layout/tier0.centers.f32',dtype='<f4',mode='r').reshape(len(ent),-1)
S=slab.max()+1
cen=np.zeros((S,C.shape[1]))
for s in range(S):
    idx=np.where(slab==s)[0]; cen[s]=np.asarray(C[idx[0]:idx[-1]+1]).mean(0)
np.save('slabcen.npy',cen)
D=((cen[:,None]-cen[None])**2).sum(2); np.fill_diagonal(D,1e9)
sr=np.bincount(slab,weights=rows).astype(int)
print('nearest-slab idx for first 40:',[int(D[s].argmin()) for s in range(40)])
print('dist consecutive', np.round([D[s,s+1] for s in range(20)],3))
print('dist nearest', np.round(D.min(1)[:20],3))
print('typical', np.median(D))
