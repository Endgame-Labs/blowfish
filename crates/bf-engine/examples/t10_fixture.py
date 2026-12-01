# /// script
# dependencies = ["numpy==2.5.4", "httpx==0.28.1"]
# ///
"""Round T10: build a synthetic clustered 768-d cosine fixture and load it into a running server.

Usage: uv run t10_fixture.py RUN_DIR PORT ROWS
Writes RUN_DIR/data/{queries.npy,truth.npy,new_vectors.npy} (queries, exact top-10 over the base corpus,
vectors for fresh rows) and loads ROWS rows (ids 0..ROWS-1, f16 `[768]f16`, cosine) in batches over HTTP.
The corpus itself is regenerated from the seed whenever needed (rows are deterministic per 50,000-row block).
"""
import json, pathlib, sys, time
import numpy as np
import httpx
from concurrent.futures import ThreadPoolExecutor

DIM, CENTERS, SIGMA, BLOCK = 768, 4096, 0.036, 50_000


def centers():
    c = np.random.default_rng(1).standard_normal((CENTERS, DIM)).astype(np.float32)
    return c / np.linalg.norm(c, axis=1, keepdims=True)


def block(b, c, n=BLOCK, salt=100):
    rng = np.random.default_rng(salt + b)
    x = c[rng.integers(0, CENTERS, n)] + SIGMA * rng.standard_normal((n, DIM)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    return x.astype(np.float16)


def main():
    run, port, rows = pathlib.Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    data = run / "data"
    data.mkdir(parents=True, exist_ok=True)
    c = centers()
    q = block(0, c, 1000, salt=900_000).astype(np.float32)
    np.save(data / "queries.npy", q)
    np.save(data / "new_vectors.npy", np.concatenate([block(b, c, salt=800_000) for b in range(4)]))
    blocks = rows // BLOCK
    if not (data / "truth.npy").exists() or np.load(data / "truth.npy").max() >= rows:
        corpus = np.concatenate([block(b, c) for b in range(blocks)]).astype(np.float32)
        best = np.zeros((len(q), 10), dtype=np.int64)
        for qs in range(0, len(q), 100):  # bounded memory: 100 queries at a time
            sims = q[qs:qs + 100] @ corpus.T
            top = np.argpartition(-sims, 10, axis=1)[:, :10]
            o = np.argsort(-np.take_along_axis(sims, top, 1), axis=1)
            best[qs:qs + 100] = np.take_along_axis(top, o, 1)
        np.save(data / "truth.npy", best)
        del corpus
    import multiprocessing as mp
    with mp.Pool(6) as pool:
        for i, _ in enumerate(pool.imap(send, [(port, b, rows) for b in range(blocks)])):
            print("loaded block", i + 1, "of", blocks, flush=True)


def send(arg):
    port, b, rows = arg
    c = centers()
    x = block(b, c)
    schema = {"vector": {"type": f"[{DIM}]f16", "ann": {"distance_metric": "cosine_distance"}}}
    client = httpx.Client(timeout=900)
    for s in range(0, BLOCK, 10_000):
        body = {"upsert_columns": {"id": list(range(b * BLOCK + s, b * BLOCK + s + 10_000)),
                                    "vector": np.round(x[s:s + 10_000].astype(np.float64), 5).tolist()}}
        if b == 0 and s == 0:
            body["schema"] = schema
            body["distance_metric"] = "cosine_distance"
        elif b == 0:
            time.sleep(0)  # the first batch must create the namespace before the others race it
        data = json.dumps(body, separators=(",", ":"))
        for _ in range(900):
            r = client.post(f"http://127.0.0.1:{port}/v2/namespaces/nq", content=data,
                            headers={"content-type": "application/json"})
            if r.status_code == 200:
                break
            time.sleep(1)  # backpressure, or the namespace is not created yet
        else:
            raise RuntimeError(r.text[:200])


if __name__ == "__main__":
    main()
