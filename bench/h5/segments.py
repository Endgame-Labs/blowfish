# /// script
# dependencies = ["zstandard==0.25.0"]
# ///
"""Round H5: the segment count, row counts, and bytes in the latest manifest of a file:// store.

Usage: uv run segments.py STORE [NS=nq]
"""
import json, pathlib, sys, zstandard

root = pathlib.Path(sys.argv[1]) / "ns" / (sys.argv[2] if len(sys.argv) > 2 else "nq") / "manifest"
f = sorted(root.glob("*.json"))[-1]
b = f.read_bytes()
i = b.find(b"\x28\xb5\x2f\xfd")
m = json.loads(zstandard.ZstdDecompressor().stream_reader(b[i:]).read()) if i >= 0 else json.loads(b)
segs = m["segments"]
rows = sorted(s["row_count"] for s in segs)
by = sum(fl["size"] for s in segs for fl in s["files"].values())
print(json.dumps({"manifest": f.name, "segments": len(segs), "rows": sum(rows), "min": rows[0], "max": rows[-1],
                  "bytes": by, "row_counts": rows}))
