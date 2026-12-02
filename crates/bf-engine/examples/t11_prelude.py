# /// script
# dependencies = ["numpy==2.5.4", "httpx==0.28.1"]
# ///
"""Round T11: write fresh rows in steady batches so the store holds small index segments no tier covers.

Usage: uv run t11_prelude.py RUN_DIR PORT BATCHES ROWS_PER_BATCH GAP_SECONDS
Rows get IDs from 20,000,000 up (half of each batch is rewrites of random base rows, with 0.01 noise),
vectors from RUN_DIR/data/new_vectors.npy. The gap exceeds the indexer's 5 s age, so each batch
becomes its own segment (compaction may merge some).
"""
import json, pathlib, sys, time
import numpy as np, httpx

run, port, batches, rows, gap = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
new = np.load(run / "data" / "new_vectors.npy")
rng = np.random.default_rng(11)
client = httpx.Client(timeout=300)
nxt = 20_000_000
for b in range(batches):
    out = []
    for i in range(rows):
        v = new[(nxt - 20_000_000) % len(new)].astype(np.float32)
        out.append({"id": nxt, "vector": np.round(v, 4).tolist()})
        nxt += 1
    r = client.post(f"http://127.0.0.1:{port}/v2/namespaces/nq", content=json.dumps({"upsert_rows": out}, separators=(",", ":")),
                    headers={"content-type": "application/json"})
    r.raise_for_status()
    print("batch", b, flush=True)
    time.sleep(gap)
