# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy"]
# ///
"""Prepare http_ingest.py request bodies from a f16 `.npy` corpus (rows x dim; the fixture `corpus.f16` is one).

Usage: uv run w11_prepare.py CORPUS.f16 BODIES_DIR [--rows N] [--batch 5000] [--dim 1024]
Same body shape as `http_ingest.py prepare` (columnar upsert, vectors as base64 f32,
schema and cosine distance in the first body), so `write_admission.py` loads them.
"""
import argparse
import base64
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("corpus", type=Path)
parser.add_argument("bodies", type=Path)
parser.add_argument("--rows", type=int, default=0)
parser.add_argument("--batch", type=int, default=5000)
parser.add_argument("--dim", type=int, default=1024)
args = parser.parse_args()
raw = np.load(args.corpus, mmap_mode="r")  # .npy of f16 rows
assert raw.dtype == np.float16 and raw.shape[1] == args.dim, (raw.dtype, raw.shape)
rows = args.rows or raw.shape[0]
args.bodies.mkdir(parents=True, exist_ok=True)
schema = {"vector": {"type": f"[{args.dim}]f16", "ann": True}}
for first in range(0, rows, args.batch):
    last = min(first + args.batch, rows)
    v = np.asarray(raw[first:last], dtype="<f4")
    cols = {"id": list(range(first, last)),
            "vector": [base64.b64encode(x.tobytes()).decode() for x in v]}
    body = {"upsert_columns": cols}
    if first == 0:
        body.update(schema=schema, distance_metric="cosine_distance")
    (args.bodies / f"{first:09}.json").write_text(json.dumps(body, separators=(",", ":")))
(args.bodies / "shape.json").write_text(json.dumps({"rows": rows, "batch": args.batch}))
