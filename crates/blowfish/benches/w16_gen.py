# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
import base64, json, sys
from pathlib import Path
import numpy as np
out=Path(sys.argv[1]); rows=int(sys.argv[2]); batch=5000; dim=1024
out.mkdir(parents=True, exist_ok=True)
rng=np.random.default_rng(1)
centers=rng.standard_normal((256,dim)).astype(np.float32)
for first in range(0,rows,batch):
    last=min(first+batch,rows)
    v=centers[rng.integers(0,256,last-first)]+0.7*rng.standard_normal((last-first,dim)).astype(np.float32)
    v=v.astype(np.float16).astype("<f4")
    cols={"id":list(range(first,last)),"vector":[base64.b64encode(x.tobytes()).decode() for x in v]}
    body={"upsert_columns":cols}
    if first==0: body.update(schema={"vector":{"type":f"[{dim}]f16","ann":True}},distance_metric="cosine_distance")
    (out/f"{first:09}.json").write_text(json.dumps(body,separators=(",",":")))
(out/"shape.json").write_text(json.dumps({"rows":rows,"batch":batch}))
