"""Round RV1: bucket bytes by object group for a file:// store.

Usage: python3 inventory.py STORE_DIR [--json]
Groups follow docs/design/disk-footprint.md: slab ANN and resident row maps, segment ANN,
documents, text indexes, filters, ids, live masks, directories, WAL, manifests, and other.
"""

import collections
import json
import os
import sys


def group(rel):
    parts = rel.split("/")
    name = parts[-1]
    if "slabs" in parts:
        return "slab ANN and row maps"
    if name.endswith(".rows-v1.bfr"):
        return "slab ANN and row maps"
    if name.startswith("ann-dir") or name.startswith("ann-dirv2") or name.startswith("ann-dir3"):
        return "ANN directories"
    if name.startswith("ann."):
        return "segment ANN"
    if name.startswith("docs"):
        return "documents"
    if name.startswith("fts"):
        return "text indexes"
    if name.startswith(("filter", "idfilter", "ids")) or name.startswith("live"):
        return "filters, ids, live masks"
    if "wal" in parts or "wal-data" in parts:
        return "WAL"
    return "other and metadata"


def main():
    root = sys.argv[1]
    sizes = collections.Counter()
    counts = collections.Counter()
    for d, _, files in os.walk(root):
        for f in files:
            p = os.path.join(d, f)
            g = group(os.path.relpath(p, root))
            sizes[g] += os.path.getsize(p)
            counts[g] += 1
    total = sum(sizes.values())
    if "--json" in sys.argv:
        print(json.dumps({"bytes": dict(sizes), "objects": dict(counts), "total": total}))
        return
    for g, n in sorted(sizes.items(), key=lambda kv: -kv[1]):
        print(f"{g:28s} {n/1e9:10.6f} GB {counts[g]:6d} objects")
    print(f"{'total':28s} {total/1e9:10.6f} GB {sum(counts.values()):6d} objects")


if __name__ == "__main__":
    main()
