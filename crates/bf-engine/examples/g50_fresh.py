# /// script
# dependencies = ["numpy==2.5.4"]
# ///
"""Round G50: recall on the freshness-biased queries, split by the kind of truth row.

Usage: uv run g50_fresh.py DATA_DIR PORT
Sends each query of fresh-queries.npy once (one connection, IDs only, `top_k` 10) and prints recall@10 against
fresh-truth.npy overall and for the truth rows that are new embeddings (ID at least 3,000,000), rewritten rows (the
last rows of the corpus), and others.
"""
import http.client, json, pathlib, sys
import numpy as np

data, port = pathlib.Path(sys.argv[1]), sys.argv[2]
q = np.load(data / "fresh-queries.npy")
truth = np.load(data / "fresh-truth.npy")
n = np.load(data / "corpus.f16", mmap_mode="r").shape[0]
half = np.load(data / "new_vectors.npy").shape[0]
c = http.client.HTTPConnection("127.0.0.1", int(port), timeout=120)
hit = {"new": [0, 0], "rewritten": [0, 0], "plain": [0, 0]}
for i in range(len(q)):
    c.request("POST", "/v2/namespaces/nq/query", json.dumps({"rank_by": ["vector", "ANN", q[i].tolist()], "top_k": 10},
                                                         separators=(",", ":")), {"content-type": "application/json"})
    r = c.getresponse()
    body = json.loads(r.read())
    got = {int(row["id"]) for row in body["rows"]}
    for t in truth[i]:
        kind = "new" if t >= 3_000_000 else "rewritten" if t >= n - half else "plain"
        hit[kind][0] += int(int(t) in got)
        hit[kind][1] += 1
tot = sum(v[0] for v in hit.values()) / sum(v[1] for v in hit.values())
print(json.dumps({"recall": round(tot, 4), **{k: {"recall": round(v[0] / max(v[1], 1), 4), "slots": v[1]} for k, v in hit.items()}}))
