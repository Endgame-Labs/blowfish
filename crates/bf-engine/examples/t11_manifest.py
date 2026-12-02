# /// script
# dependencies = ["zstandard==0.25.0"]
# ///
"""Round T11: uncovered segments and rows over a file:// store's manifest history.

Usage: uv run t11_manifest.py STORE [LAST_N]
One line per manifest version: the segments no tier covers (directly or through lineage), their rows, and the largest.
"""
import json, pathlib, sys, zstandard

root = pathlib.Path(sys.argv[1]) / "ns" / "nq" / "manifest"
files = sorted(root.glob("*.json"))
if len(sys.argv) > 2:
    files = files[-int(sys.argv[2]):]
for f in files:
    b = f.read_bytes()
    i = b.find(b"\x28\xb5\x2f\xfd")
    try:
        m = json.loads(zstandard.ZstdDecompressor().stream_reader(b[i:]).read()) if i >= 0 else json.loads(b)
    except Exception:  # noqa: BLE001  (a version in another encoding)
        continue
    tiers = m.get("ann_tiers", {}).get("vector", [])
    covered = {c["segment"] for t in tiers for c in t.get("covered", [])}
    targets = {p["target"] for e in m.get("lineage", []) for p in e.get("parts", [])}
    segs = m.get("segments", [])
    unc = [s for s in segs if s["id"] not in covered and s["id"] not in targets]
    print(f.name[-8:-5], "t", int(f.stat().st_mtime) % 100000, "segments", len(segs), "uncovered", len(unc),
          "rows", sum(s["row_count"] for s in unc), "largest", max([s["row_count"] for s in unc] or [0]), "tiers", len(tiers))
