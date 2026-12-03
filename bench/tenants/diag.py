"""Diagnose blowfish's per-query floor on tiny tenants: strong vs eventual consistency, 40 and 2,500 rows.
Usage: python diag.py DATA_DIR URL   (a running blowfish with an empty store)"""
import json, sys, time
from pathlib import Path
import numpy as np
import tenants as T
from engines import HttpEngine

d = T.Data(Path(sys.argv[1]))
e = HttpEngine(sys.argv[2])
for name, n in (("diag-small", 40), ("diag-large", 2500)):
    a0, _ = d.rows(5)
    e.create_fill(name, 9_000_000, np.asarray(d.vec[a0:a0 + n]), d.texts[a0:a0 + n])
    time.sleep(8)
    for cons in (None, "eventual"):
        lat = []
        for i in range(300):
            body = {"rank_by": ["vector", "ANN", [float(x) for x in d.q[i]]], "top_k": 10, "include_attributes": ["id"]}
            if cons:
                body["consistency"] = {"level": cons}
            b = json.dumps(body).encode()
            t = time.perf_counter()
            e._req("POST", f"/v2/namespaces/{name}/query", b)
            lat.append((time.perf_counter() - t) * 1000)
        lat = lat[20:]
        print(json.dumps({"rows": n, "consistency": cons or "strong", "p50_ms": round(float(np.percentile(lat, 50)), 2),
                          "p90_ms": round(float(np.percentile(lat, 90)), 2)}), flush=True)
    e.delete(name)
