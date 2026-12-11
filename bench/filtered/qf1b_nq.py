"""Round QF1b: filtered recall@10 on warm NQ (2,681,468 rows, namespace `nq`, which has only `id`), for the arm named in
/tmp/qf1_arm of the measurement build (`--arms` lists them; the script writes the file). Filters are id ranges (`id < share of the rows`), truth is exact brute force over the
corpus. Usage: qf1b_nq.py DATA --url U [--arms base,a] [--n 300] [--shares 0.5,0.05]
Prints one JSON line per filter."""
import argparse, http.client, json, time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("data", type=Path); p.add_argument("--url", required=True); p.add_argument("--arms", default="base,a")
p.add_argument("--n", type=int, default=300); p.add_argument("--shares", default="0.5,0.05"); p.add_argument("--namespace", default="nq")
a = p.parse_args()
corpus = np.load(a.data / "corpus.f16", mmap_mode="r")
q = np.load(a.data / "queries.npy")[: a.n]
qn = q / np.linalg.norm(q, axis=1, keepdims=True)
scores = np.empty((len(q), len(corpus)), np.float32)
for s in range(0, len(corpus), 50_000):
    blk = np.asarray(corpus[s : s + 50_000], dtype=np.float32)
    blk /= np.linalg.norm(blk, axis=1, keepdims=True)
    scores[:, s : s + len(blk)] = qn @ blk.T
u = urlparse(a.url)
conn = http.client.HTTPConnection(u.hostname, u.port, timeout=600)
for share in [float(x) for x in a.shares.split(",")]:
    cut = int(len(corpus) * share)
    truth = np.argpartition(-scores[:, :cut], 10, axis=1)[:, :10]
    for arm in a.arms.split(","):
        Path("/tmp/qf1_arm").write_text(arm + "\n")
        time.sleep(1)
        hit = 0
        for i, v in enumerate(q):
            body = {"rank_by": ["vector", "ANN", [float(x) for x in v]], "top_k": 10, "include_attributes": ["id"],
                    "filters": ["id", "Lt", cut], "consistency": {"level": "eventual"}}
            conn.request("POST", f"/v2/namespaces/{a.namespace}/query", json.dumps(body), {"content-type": "application/json"})
            r = conn.getresponse()
            d = json.loads(r.read())
            assert r.status == 200, d
            hit += len({int(x["id"]) for x in d["rows"]} & set(truth[i].tolist()))
        print(json.dumps({"arm": arm, "share": share, "allowed": cut, "queries": len(q), "recall10": round(hit / (10 * len(q)), 4)}), flush=True)
