# Round C48: sizes and a cold-latency model of a tier-level leaf-occupancy sidecar.
# Inputs are the recorded C38/C40 stage timelines (10M, 55 slabs, 15,611 leaves, ~640 rows per leaf).
# usage: uv run crates/bf-engine/examples/c48_model.py
import math

ROWS, LEAVES = 10_000_000, 15_611
per_leaf = ROWS / LEAVES

# Probability a leaf holds no match under independent thinning (a lower bound on occupancy when
# the filter correlates with the vector clusters, which only concentrates matches).
def empty_leaf_share(p): return (1 - p) ** per_leaf

print("shape            p        empty leaves   occupied leaves")
for name, p in [("7.9% (s)", 0.079), ("0.64% (z)", 0.0064), ("id<1000", 1e-4)]:
    e = empty_leaf_share(p)
    occ = LEAVES * (1 - e) if name != "id<1000" else min(1000, LEAVES)
    print(f"{name:14s} {p:8.4f} {e:12.4f} {occ:12.0f}")

# Sidecar size: exact u16 count per (value, leaf) for a categorical attribute; one bitmap per
# range bucket for a numeric one (superset only: it cannot give exact counts).
values = 40
dense = values * LEAVES * 2
buckets = 1024
bitmaps = buckets * LEAVES / 8
print(f"categorical, {values} values, u16 counts: {dense/1e6:.2f} MB; numeric, {buckets} buckets: {bitmaps/1e6:.2f} MB")

# Latency model. Baseline timeline p50 ms from C38 (candidate column) and C40 acceptance rows.
# Today's plan (first leaf GET) is at 197 ms for the 7.9% filter. With the sidecar the plan needs
# the directory (known at ~95 ms, C38) and the sidecar GET; ranking and planning take ~15 ms.
cases = {
    # name: (current p50 ms, today plan ms, rows must be located exactly, C40/C38 source)
    "7.9% filter":  (590.4, 197, False),
    "0.64% filter": (718.2, 197, False),
    "id < 1000":    (287.9, 209, True),
}
for label, plan_new in [("generous (plan at 85 ms)", 85), ("realistic (plan at 110 ms)", 110)]:
    print(label)
    for name, (cur, plan_now, exact) in cases.items():
        if exact:
            # exact-row path: `member.locations(live, ..)` needs every slab's row map and the
            # filter result to know which rows to read, and `matching` (an exact count) to pick the path.
            new = cur
        else:
            new = cur - (plan_now - plan_new)  # scan reads start earlier; scoring waits for masks (~189 ms)
        print(f"  {name:13s} {cur:6.1f} -> {new:6.1f} ms  ({cur/new:.2f}x)")
