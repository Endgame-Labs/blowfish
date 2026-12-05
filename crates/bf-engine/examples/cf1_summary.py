"""Round CF1: summarize `cf1_first.py` output. Usage: cf1_summary.py FILE.jsonl [FILE.jsonl ...]

Per shape and arm: p50 and p90 across starts of the first query, the first ten queries' total, and the cold p50,
plus median requests and megabytes of the first query and of the first ten, and the distinct answer digests."""
import json, statistics as st, sys
from collections import defaultdict

rows = defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        r = json.loads(line)
        rows[(r["shape"], r["arm"])].append(r)


def p(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(len(xs) * q))]


print("shape arm n | first p50/p90 | first10 p50/p90 | cold p50 | late p50 | warm p50 | first GETs/MB | first10 GETs/MB | digests")
for (shape, arm), rs in sorted(rows.items()):
    f = lambda k: [r[k] for r in rs if r[k] is not None]
    print(
        f"{shape} {arm} {len(rs)} | {st.median(f('first_ms')):.0f}/{p(f('first_ms'), .9):.0f} | "
        f"{st.median(f('first10_ms')):.0f}/{p(f('first10_ms'), .9):.0f} | {st.median(f('cold_p50')):.1f} | "
        f"{st.median(f('late_p50')):.1f} | {st.median(f('warm_p50')):.1f} | "
        f"{st.median(f('first_gets')):.0f}/{st.median(f('first_bytes')) / 1e6:.1f} | "
        f"{st.median(f('first10_gets')):.0f}/{st.median(f('first10_bytes')) / 1e6:.1f} | {sorted({r['digest'] for r in rs})}"
    )
