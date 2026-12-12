"""Turn the SIFT1M files (corpus-texmex: sift_base.fvecs, sift_query.fvecs, sift_groundtruth.ivecs) into
base.npy (f32), queries.npy (f32), and truth.npy (the exact top 10 by squared L2).
Usage: uv run python prep.py SIFT_DIR OUT_DIR [ROWS]    (ROWS < 1,000,000 keeps a prefix and recomputes the truth)"""
import sys
from pathlib import Path

import numpy as np


def fvecs(p):
    a = np.fromfile(p, dtype=np.int32)
    d = a[0]
    return a.reshape(-1, d + 1)[:, 1:].copy().view(np.float32)


src, out = Path(sys.argv[1]), Path(sys.argv[2])
rows = int(sys.argv[3]) if len(sys.argv) > 3 else 1_000_000
out.mkdir(parents=True, exist_ok=True)
base = fvecs(src / "sift_base.fvecs")[:rows]
q = fvecs(src / "sift_query.fvecs")
if rows >= 1_000_000:
    gt = np.fromfile(src / "sift_groundtruth.ivecs", dtype=np.int32).reshape(-1, 101)[:, 1:11]
else:
    nb, truth = (base * base).sum(1), []
    for i in range(0, len(q), 200):
        part = q[i : i + 200]
        d = nb[None, :] - 2 * part @ base.T
        truth.append(np.argsort(d, axis=1)[:, :10])
    gt = np.concatenate(truth)
np.save(out / "base.npy", base)
np.save(out / "queries.npy", q)
np.save(out / "truth.npy", gt.astype(np.int64))
print(base.shape, q.shape, gt.shape)
