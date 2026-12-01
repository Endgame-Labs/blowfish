# /// script
# dependencies = ["numpy==2.5.4"]
# ///
"""Round G50: a 5 percent delta of two kinds through the HTTP API: FRACTION/2 of the rows rewritten (same ID, same
vector, a new `title`: the last rows) and FRACTION/2 new embeddings (new IDs from NEW_BASE, each the mean of two random corpus rows), so the automatic recluster publishes one delta tier over them.

Usage: uv run g50_delta.py DATA_DIR PORT FRACTION [BATCH]
DATA_DIR holds corpus.f16 (rows x 1,024 f16). Writes DATA_DIR/new_vectors.npy (the new rows' f32 vectors, in ID
order) and prints the counts and the wall time.
"""
import http.client, json, pathlib, sys, threading, time
import numpy as np

NEW_BASE = 3_000_000
data, port, fraction, *rest = sys.argv[1:]
batch = int(rest[0]) if rest else 200
data = pathlib.Path(data)
corpus = np.load(data / "corpus.f16", mmap_mode="r")
n = corpus.shape[0]
half = int(n * float(fraction) / 2)
rng = np.random.default_rng(50)
# A new embedding sits between two unrelated documents: near neither, and in no base row's immediate neighborhood.
first = np.sort(rng.choice(n, half, replace=False))
second = np.sort(rng.choice(n, half, replace=False))
fresh = (np.asarray(corpus[first], dtype=np.float32) + np.asarray(corpus[second], dtype=np.float32)) / 2
np.save(data / "new_vectors.npy", fresh)
jobs = [("rewrite", s) for s in range(n - half, n, batch)] + [("new", s) for s in range(0, half, batch)]
lock = threading.Lock()
done = {"rewrite": 0, "new": 0}
errors = []


def work():
    c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=600)
    while True:
        with lock:
            if not jobs:
                return
            kind, s = jobs.pop(0)
        if kind == "rewrite":
            rows = [{"id": r, "vector": np.asarray(corpus[r], dtype=np.float32).tolist(), "title": f"g50 rewritten {r}"}
                    for r in range(s, min(s + batch, n))]
        else:
            rows = [{"id": NEW_BASE + r, "vector": fresh[r].tolist(), "title": f"g50 new {r}"}
                    for r in range(s, min(s + batch, half))]
        c.request("POST", "/v2/namespaces/nq", json.dumps({"upsert_rows": rows}, separators=(",", ":")),
                  {"content-type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        if r.status != 200:
            errors.append((r.status, raw[:200]))
        with lock:
            done[kind] += len(rows)


t0 = time.monotonic()
threads = [threading.Thread(target=work) for _ in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
print(json.dumps({**done, "first_rewritten_id": n - half, "new_base": NEW_BASE, "errors": errors[:3],
                  "seconds": round(time.monotonic() - t0, 1)}))
