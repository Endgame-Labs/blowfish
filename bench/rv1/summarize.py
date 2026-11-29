"""Round RV1: one line per measured run in a results directory (latency p50/p90 and recall)."""

import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
for f in sorted(root.glob("*.jsonl")):
    for line in f.read_text().splitlines():
        r = json.loads(line)
        lat = r["latency_ms"]
        print(f"{r['tag']:20s} p50 {lat['p50']:6.1f}  p90 {lat['p90']:6.1f}  p99 {lat['p99']:6.1f}  mean {lat['mean']:6.1f}")
for f in sorted(root.glob("*.quality.json")):
    q = json.loads(f.read_text().splitlines()[-1])
    print(f"{f.name.removesuffix('.quality.json'):20s} recall@10 {q['recall10']:.6f}  sha256 {q['sha256'][:16]}")
