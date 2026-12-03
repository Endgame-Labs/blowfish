"""Build the NB3 tenant dataset from the first 1,000,000 rows of BEIR NQ (Cohere embed-english-v3, 1,024-d).

Usage: uv run python -I prepare.py RAW_DIR OUT_DIR
RAW_DIR holds corpus/0000.parquet and queries/test.parquet (see ../nq/download.sh). Output in OUT_DIR:
  vectors.npy   f16 [rows,1024], tenant-contiguous (tenant t owns rows offsets[t]:offsets[t+1])
  texts.txt     one line per row: the passage title plus its first 160 characters
  tenants.json  {"sizes": [...], "offsets": [...]}  tenant t is named f"t{t:05d}"; tenants 0..99 are the large tier
  queries.npy   f32 [3452,1024] unit-normalised query vectors; queries.txt the query texts

Size mix (seeded): 100 tenants of 2,000 to 3,000 rows, 900 of 300 to 540, and 9,000 of 20 to 60. The brief's
brief's ranges (2,000 to 5,000 and 300 to 600) would total 1.1M rows, and the source shard has 1.0M, so the two upper bounds are trimmed.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

raw, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(20261203)
sizes = np.concatenate([rng.integers(2000, 3001, 100), rng.integers(300, 541, 900), rng.integers(20, 61, 9000)])
offsets = np.concatenate([[0], np.cumsum(sizes)])
total = int(offsets[-1])
print("tenants", len(sizes), "rows", total, "large", sizes[:100].sum(), "medium", sizes[100:1000].sum(), "small", sizes[1000:].sum())
assert total <= 1_000_000
perm = rng.permutation(1_000_000)[:total]
perm_sorted_idx = np.argsort(perm)

pf = pq.ParquetFile(raw / "corpus" / "0000.parquet")
vec = np.lib.format.open_memmap(out / "vectors.npy", "w+", np.float16, (total, 1024))
texts = [None] * total
pos = {int(r): i for i, r in enumerate(perm)}  # source row -> destination row
base = 0
for batch in pf.iter_batches(batch_size=20000, columns=["title", "text", "emb"]):
    n = batch.num_rows
    emb = np.asarray(batch.column("emb").values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(n, 1024)
    titles, body = batch.column("title").to_pylist(), batch.column("text").to_pylist()
    for j in range(n):
        d = pos.get(base + j)
        if d is not None:
            vec[d] = emb[j].astype(np.float16)
            texts[d] = (titles[j] + ". " + body[j][:160]).replace("\n", " ")
    base += n
    print("rows", base, flush=True)
vec.flush()
(out / "texts.txt").write_text("\n".join(texts) + "\n")
(out / "tenants.json").write_text(json.dumps({"sizes": sizes.tolist(), "offsets": offsets.tolist()}))
q = pq.read_table(raw / "queries" / "test.parquet")
qe = np.array(q.column("emb").combine_chunks().values.to_numpy(zero_copy_only=False), dtype=np.float32).reshape(-1, 1024).copy()
qe /= np.linalg.norm(qe, axis=1, keepdims=True)
np.save(out / "queries.npy", qe)
(out / "queries.txt").write_text("\n".join(t.replace("\n", " ") for t in q.column("text").to_pylist()) + "\n")
print("done")
