"""Round C55: what does a real cold 10M ANN query read, by leaf? Usage:
trace_layout.py ENTRIES.tsv SERVER.log   (entries from crates/bf-engine/examples/c16_layout.rs; log from a
BF_TRACE_READS=1 BF_TRACE_STAGES=1 server run). Standard library only."""
import bisect, collections, json, re, statistics as st, sys

ent = collections.defaultdict(list)  # slab key -> [(blob_start, vec_start, vec_end, rows, cluster)]
for l in open(sys.argv[1]):
    f = l.rstrip("\n").split("\t")
    seg, cl, n, vs, ve, bs, be = map(int, f[:7])
    ent[f[7]].append((bs, vs, ve, n, cl))
front_end, front, vec_ix = {}, {}, {}
for k, v in ent.items():
    v.sort()
    starts = [e[0] for e in v]
    # a leaf's front extent (blob + codes) runs to the next leaf's blob
    front[k] = (starts, [(starts[i + 1] if i + 1 < len(v) else None) for i in range(len(v))], v)
    vs = sorted((e[1], e[2], i) for i, e in enumerate(v))
    vec_ix[k] = (vs, [x[0] for x in vs])
    front_end[k] = min(e[1] for e in v)  # codes all sit before the first vector

qs, cur = [], {"reads": []}
for line in open(sys.argv[2]):
    if line.startswith("QUERY snapshot="):  # one summary line closes each query
        if cur["reads"]:
            qs.append(cur)
        cur = {"reads": []}
    elif m := re.match(r"TRACE_READ (\S+) (\d+) (\d+) (\d+) (\d+) (\d+)", line):
        cur["reads"].append((m[1][m[1].find("ns/"):], int(m[2]), int(m[3]), int(m[5]), int(m[6])))  # key a b stop_ms dur_ms
out = []
for q in qs:
    t0 = min(r[3] - r[4] for r in q["reads"])
    codes, vecs = [], []
    for key, a, b, stop, dur in q["reads"]:
        if key not in ent:
            continue
        rec = (stop - dur - t0, dur, b - a, a, b, key)
        (codes if a < front_end[key] else vecs).append(rec)
    out.append((codes, vecs))
    # leaves touched by the vector reads, and their codes read
    leaves = set()
    for _, _, _, a, b, key in vecs:
        vs, vstarts = vec_ix[key]
        i = bisect.bisect_right(vstarts, a) - 1
        while i < len(vs) and vs[i][0] < b:
            leaves.add((key, vs[i][2])); i += 1
    cs = [c for c in codes]
    def pc(v, p): v = sorted(v); return v[min(len(v) - 1, int(p / 100 * len(v)))] if v else 0
    print(f"q: code reads {len(codes):>4} bytes {sum(c[2] for c in codes)/1e6:6.1f} MB  dur p50 {pc([c[1] for c in codes],50)} p90 {pc([c[1] for c in codes],90)} | "
          f"vec reads {len(vecs):>3} bytes {sum(c[2] for c in vecs)/1e3:6.0f} KB leaves {len(leaves):>3} size p50 {pc([c[2] for c in vecs],50)} "
          f"dur p50 {pc([c[1] for c in vecs],50)} p90 {pc([c[1] for c in vecs],90)} max {max([c[1] for c in vecs], default=0)} "
          f"| code span {min([c[0] for c in codes], default=0)}..{max([c[0]+c[1] for c in codes], default=0)} vec span {min([c[0] for c in vecs], default=0)}..{max([c[0]+c[1] for c in vecs], default=0)} ms")
json.dump([{"codes": c, "vecs": v} for c, v in out], open(sys.argv[2] + ".reads.json", "w"))

# ---- Part 2: per query, the gap between a leaf's code read and its vector read, and how many code reads
# each candidate layout would need for the same probed leaves.
print()
print("per query: leaves probed | today code reads | reads if each leaf = one unit (G=1,2,3,4 leaves per unit) | vec-read gap after its leaf's codes: p50 p90 max ms, share <=100 ms")
allgaps = []
for (codes, vecs) in out:
    probed = collections.defaultdict(set)  # slab -> {front index}
    leaf_code_end = {}
    for (st_, dur, ln, a, b, key) in codes:
        starts, _, v = front[key]
        i = max(0, bisect.bisect_right(starts, a) - 1)  # a read can start inside the leaf (after its blob)
        while i < len(starts) and starts[i] < b:
            probed[key].add(i)
            leaf_code_end[(key, i)] = min(leaf_code_end.get((key, i), 1e18), st_ + dur)
            i += 1
    reads = {}
    for G in (1, 2, 3, 4):
        n = 0
        for key, idx in probed.items():
            prev = None
            for i in sorted(idx):
                if prev is None or i != prev + 1 or i // G != prev // G:
                    n += 1
                prev = i
        reads[G] = n
    # map each vector read to its leaf's front index
    gaps = []
    for (st_, dur, ln, a, b, key) in vecs:
        vs, vstarts = vec_ix[key]
        i = bisect.bisect_right(vstarts, a) - 1
        if i < 0 or i >= len(vs):
            continue
        leaf = vs[i][2]  # index into the blob-sorted list
        end = leaf_code_end.get((key, leaf))
        if end is not None:
            gaps.append(st_ - end)
    allgaps += gaps
    g = sorted(gaps) or [0]
    print(f"leaves {sum(len(s) for s in probed.values()):>4} | today {len(codes):>4} | " + " ".join(f"G{G}:{reads[G]:>4}" for G in reads) +
          f" | gap p50 {g[len(g)//2]:.0f} p90 {g[int(.9*len(g))]:.0f} max {g[-1]:.0f}, <=100ms {sum(x <= 100 for x in gaps)/max(1,len(gaps)):.0%} (n={len(gaps)})")
g = sorted(allgaps)
print(f"all queries: vec reads {len(g)}, gap p10 {g[len(g)//10]:.0f} p50 {g[len(g)//2]:.0f} p90 {g[int(.9*len(g))]:.0f} ms; <=100 ms {sum(x<=100 for x in g)/len(g):.0%}, <=200 ms {sum(x<=200 for x in g)/len(g):.0%}")

# ---- Part 3: model the rerank wave if each leaf's vectors sat next to its codes. A vector read that took
# 55 ms or more (S3 cold) saves what the c55 probe measured for its gap after the code read (see `saving`), down to 25 ms.
def saving(gap):
    # probe p50 savings vs the far control: 39 to 49 at 20 ms, 33 to 43 at 50 ms, 21 to 29 at 100 ms, 46 to 67 at
    # 150 to 1,000 ms, about 14 at 3 s. Use a flat 40 up to 1 s (below most of the probe's rows), none beyond.
    return 40 if gap <= 1000 else 0
totals = [int(m[1]) / 1000 for l in open(sys.argv[2]) if (m := re.match(r"QUERY snapshot=\d+us exec=\d+us total=(\d+)us", l))]
print()
print("query | total ms | rerank wave end (ms from first read) today -> modeled | saved ms | % of total")
rows = []
for qi, (codes, vecs) in enumerate(out):
    leaf_code_end = {}
    for (st_, dur, ln, a, b, key) in codes:
        starts, _, v = front[key]
        i = max(0, bisect.bisect_right(starts, a) - 1)  # a read can start inside the leaf (after its blob)
        while i < len(starts) and starts[i] < b:
            leaf_code_end[(key, i)] = min(leaf_code_end.get((key, i), 1e18), st_ + dur); i += 1
    ends, new_ends = [], []
    med = sorted(r[0] for r in vecs)[len(vecs) // 2]
    # reads that start long after the rest depend on the wave's answers (they start when it ends), so they
    # move earlier by whatever the wave gains: only the first wave's reads are modeled.
    for (st_, dur, ln, a, b, key) in [v for v in vecs if v[0] <= med + 60]:
        vs, vstarts = vec_ix[key]
        i = bisect.bisect_right(vstarts, a) - 1
        end = leaf_code_end.get((key, vs[i][2])) if 0 <= i < len(vs) else None
        nd = dur
        if end is not None and dur >= 55:
            nd = max(25, dur - saving(st_ - end))
        ends.append(st_ + dur); new_ends.append(st_ + nd)
    saved = max(ends) - max(new_ends)
    # the read that ends the wave may be the code scan, not vectors: take the saved time at face value
    tot = totals[qi] if qi < len(totals) else float("nan")
    rows.append((tot, saved))
    print(f"q{qi:<2} | {tot:6.0f} | {max(ends):5.0f} -> {max(new_ends):5.0f} | {saved:5.0f} | {saved/tot:5.1%}")
s = sorted(r[1] for r in rows); t = sorted(r[0] for r in rows); f = sorted(r[1] / r[0] for r in rows)
print(f"saved p50 {s[len(s)//2]:.0f} ms, mean {sum(s)/len(s):.0f}; total p50 {t[len(t)//2]:.0f}; saved share p50 {f[len(f)//2]:.1%}")

# ---- Part 4: how far from its codes would each reranked vector sit? Layout: a unit of G leaves (in the
# slab's current leaf order) is [codes of the G leaves][vectors of the G leaves in order]; the distance is from
# the unit's last code byte to the read's first byte. The probe saw full warmth to 2 MiB, partial at 4 MiB.
print()
print("vector read distance from its unit's codes (share of reads): G | <=1 MiB | <=2 MiB | <=4 MiB | max unit vectors MiB p90")
for G in (1, 2, 3, 4):
    dist = []
    for codes, vecs in out:
        for (st_, dur, ln, a, b, key) in vecs:
            vs, vstarts = vec_ix[key]
            i = bisect.bisect_right(vstarts, a) - 1
            if i < 0 or a >= vs[i][1]:
                continue
            leaf = vs[i][2]
            v = front[key][2]
            g0 = leaf - leaf % G
            before = sum(v[j][2] - v[j][1] for j in range(g0, leaf))
            dist.append(before + (a - v[leaf][1]))
    d = sorted(dist)
    print(f"G{G} | " + " | ".join(f"{sum(x <= m << 20 for x in d)/len(d):.0%}" for m in (1, 2, 4)) + f" | n={len(d)}")

# ---- Part 5: Part 3 again per layout, with the distance too: full saving within 2 MiB, 25 ms in 2 to 4 MiB
# (the probe: +4 MiB 45 ms against 80 far, +8 MiB 62), none beyond, and none after a gap over 1 s.
print()
print("modeled saving per layout (13 cold queries; ms saved from each query, p10 / p50 / p90 / mean, and share of the query's total at p50; code GETs per query p50 vs today)")
for G in (1, 2, 3, 4):
    saved_all, share, nreads = [], [], []
    for qi, (codes, vecs) in enumerate(out):
        lce = {}
        for (st_, dur, ln, a, b, key) in codes:
            starts, _, v = front[key]
            i = max(0, bisect.bisect_right(starts, a) - 1)
            while i < len(starts) and starts[i] < b:
                lce[(key, i)] = min(lce.get((key, i), 1e18), st_ + dur); i += 1
        med = sorted(r[0] for r in vecs)[len(vecs) // 2]
        ends, new = [], []
        for (st_, dur, ln, a, b, key) in [v for v in vecs if v[0] <= med + 60]:
            vs, vstarts = vec_ix[key]
            i = bisect.bisect_right(vstarts, a) - 1
            nd = dur
            if 0 <= i < len(vs) and a < vs[i][1] and dur >= 55:
                leaf = vs[i][2]; v = front[key][2]
                g0 = leaf - leaf % G
                d = sum(v[j][2] - v[j][1] for j in range(g0, leaf)) + (a - v[leaf][1])
                end = lce.get((key, leaf))
                if end is not None and st_ - end <= 1000:
                    sv = 40 if d <= 2 << 20 else 25 if d <= 4 << 20 else 0
                    nd = max(25, dur - sv)
            ends.append(st_ + dur); new.append(st_ + nd)
        sv = max(ends) - max(new)
        saved_all.append(sv); share.append(sv / totals[qi])
    a = sorted(saved_all); f = sorted(share)
    print(f"G{G}: saved p10 {a[1]:.0f} p50 {a[len(a)//2]:.0f} p90 {a[-2]:.0f} mean {sum(a)/len(a):.0f} ms; share p50 {f[len(f)//2]:.1%}")

# ---- Part 6 (coordinator's question): instead of a layout, fetch whole leaves' vectors speculatively with the
# codes. Leaves are ordered by when their code read started (the scan reads the nearest centers first). For
# the first N leaves in that order: what share of the reranked reads they cover, and the bytes of their vectors.
print()
print("speculative whole-leaf vector fetch of the first N probed leaves (code-read order): N | share of rerank reads covered p50 (p10) | vector MB fetched p50 | rerank-read bytes today MB p50")
for N in (25, 50, 100, 150, 200, 300):
    cov, mb, today = [], [], []
    for codes, vecs in out:
        order = []  # (start, key, idx)
        for (st_, dur, ln, a, b, key) in codes:
            starts, _, v = front[key]
            i = max(0, bisect.bisect_right(starts, a) - 1)
            while i < len(starts) and starts[i] < b:
                order.append((st_, key, i)); i += 1
        order = sorted(set(order))[:N]
        first = {(k, i) for _, k, i in order}
        hit = tot = 0
        for (st_, dur, ln, a, b, key) in vecs:
            vs, vstarts = vec_ix[key]
            i = bisect.bisect_right(vstarts, a) - 1
            if 0 <= i < len(vs) and a < vs[i][1]:
                tot += 1; hit += (key, vs[i][2]) in first
        cov.append(hit / max(1, tot))
        mb.append(sum(front[k][2][i][2] - front[k][2][i][1] for k, i in first) / 1e6)
        today.append(sum(v[2] for v in vecs) / 1e6)
    c = sorted(cov); m = sorted(mb)
    print(f"N={N:>3} | {c[len(c)//2]:.0%} ({c[1]:.0%}) | {m[len(m)//2]:.0f} MB | {sorted(today)[len(today)//2]:.1f}")

if len(sys.argv) > 3:  # debug: timeline of the vector reads of query N
    codes, vecs = out[int(sys.argv[3])]
    for r in sorted(vecs, key=lambda r: r[0] + r[1])[-12:]:
        print(f"  vec start {r[0]:6.0f} dur {r[1]:4.0f} end {r[0]+r[1]:6.0f} len {r[2]}")
    ce = max(c[0] + c[1] for c in codes)
    print("  last code read end", ce, " vec start p10/p50/p90", [sorted(r[0] for r in vecs)[int(len(vecs) * p)] for p in (.1, .5, .9)])

if len(sys.argv) > 3:
    codes, vecs = out[int(sys.argv[3])]
    lce = {}
    for (st_, dur, ln, a, b, key) in codes:
        starts, _, v = front[key]
        i = max(0, bisect.bisect_right(starts, a) - 1)  # a read can start inside the leaf (after its blob)
        while i < len(starts) and starts[i] < b:
            lce[(key, i)] = min(lce.get((key, i), 1e18), st_ + dur); i += 1
    bad = 0
    for (st_, dur, ln, a, b, key) in vecs:
        vs, vstarts = vec_ix[key]
        i = bisect.bisect_right(vstarts, a) - 1
        inside = i >= 0 and a < vs[i][1]
        if not (inside and (key, vs[i][2]) in lce):
            bad += 1
            if bad <= 6:
                print(f"  unmapped: start {st_:.0f} dur {dur} len {ln} off {a} inside_leaf_vecs {inside} leaf_code_read {inside and (key, vs[i][2]) in lce} slab_vec_min {front_end[key]} size?")
    print("  unmapped", bad, "of", len(vecs))
