"""Adapter smoke test: python smoke.py ENGINE URL [opt=val ...]. Fills two tiny tenants, queries, deletes one."""
import argparse, sys, time
import numpy as np
import tenants as T
import engines

eng_name, url = sys.argv[1], sys.argv[2]
a = argparse.Namespace(engine=eng_name, url=url, opts=dict(o.split("=", 1) for o in sys.argv[3:]), key="")
a.engine_class = {"qdrant": "QdrantEngine", "qdrant_single": "QdrantSingleEngine", "lancedb": "LanceEngine",
                  "opensearch": "OpenSearchEngine", "opensearch_single": "OpenSearchSingleEngine",
                  "paradedb": "ParadeEngine", "paradedb_single": "ParadeSingleEngine"}
e = T.make_engine(a)
e.setup()
rng = np.random.default_rng(1)
v = rng.standard_normal((60, 1024)).astype(np.float16)
txt = [f"hello world doc number {i} tigers" for i in range(60)]
e.create_fill("nb3-ta", 100, v[:30], txt[:30])
e.create_fill("nb3-tb", 200, v[30:], txt[30:])
e.settle()
time.sleep(2)
q = v[3].astype(np.float32)
print("ids", e.query_ids("nb3-ta", q, 5))
print("vec", e.query("nb3-ta", q, "", "vec", 5))
if e.bm25:
    print("bm25", e.query("nb3-ta", q, "tigers world", "bm25", 5))
e.delete("nb3-ta")
try:
    e.query("nb3-ta", q, "", "vec", 5)
    print("query after delete: no error (shared engine?)")
except Exception as ex:
    print("query after delete fails:", str(ex)[:80])
print("tb still", e.query_ids("nb3-tb", v[40].astype(np.float32), 3)[0])
