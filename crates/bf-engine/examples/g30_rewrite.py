# /// script
# dependencies = ["numpy==2.5.4"]
# ///
"""Round G30: rewrite a share of NQ rows (same ID, same vector, a new `title`) through the HTTP API, the Round R3
"5 percent rewritten" shape, so the automatic recluster publishes a delta tier over them.

Usage: uv run g30_rewrite.py DATA_DIR PORT FRACTION [BATCH]
DATA_DIR holds corpus.f16 (rows x 1,024 f16). Rewrites the last FRACTION of the rows (IDs are the row numbers)
in batches of BATCH (default 200) over 4 connections. Prints the count written and the wall time.
"""
import http.client, json, pathlib, sys, threading, time
import numpy as np

data, port, fraction, *rest = sys.argv[1:]
batch = int(rest[0]) if rest else 200
corpus = np.load(pathlib.Path(data) / "corpus.f16", mmap_mode="r")
n = corpus.shape[0]
first = n - int(n * float(fraction))
starts = list(range(first, n, batch))
lock = threading.Lock()
done = [0]
errors = []


def work():
    c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=600)
    while True:
        with lock:
            if not starts:
                return
            s = starts.pop(0)
        rows = [{"id": r, "vector": corpus[r].astype(np.float32).tolist(), "title": f"g30 rewritten {r}"}
                for r in range(s, min(s + batch, n))]
        c.request("POST", "/v2/namespaces/nq", json.dumps({"upsert_rows": rows}, separators=(",", ":")),
                  {"content-type": "application/json"})
        r = c.getresponse()
        raw = r.read()
        if r.status != 200:
            errors.append((r.status, raw[:200]))
        with lock:
            done[0] += len(rows)


t0 = time.monotonic()
threads = [threading.Thread(target=work) for _ in range(4)]
[t.start() for t in threads]
[t.join() for t in threads]
print(json.dumps({"rewritten": done[0], "first_id": first, "errors": errors[:3], "seconds": round(time.monotonic() - t0, 1)}))
