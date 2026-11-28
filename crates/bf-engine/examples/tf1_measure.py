# /// script
# requires-python = ">=3.12"
# ///
"""Round TF1: offline size model for a smaller text segment (format 7 fixture, .bft files).

usage: tf1_measure.py TERMS_BIN WORKLOAD.json FIRST N FILE...
  TERMS_BIN is the release build of crates/bf-text/examples/tf1_terms.rs, run once per FILE.

Per section it prints the bytes each change saves, and per cold query the dictionary-bundle bytes the query's
terms touch (the chunk index routes a term to the bundle with the greatest first key at or below it, the whole
bundle is fetched and checksummed), today and with each change. Changes are cumulative:
  a  drop the record size word and the record CRC (the bundle CRC covers a record), and the per-block posting
     CRC of short terms (their postings sit inside the bundle); long terms keep theirs (read by range).
  b  drop the FST reservation padding (bundle-relative values, or a fixed-point reservation).
  c1 short terms: the first block's posting offset is implicit (the payload follows the record); the position
     offset becomes a varint from the bundle's first position offset.
  c2 single-block terms: first/last/max_tf/min_length come from the fetched postings (only `first` is kept, as
     the first posting's row), so a record keeps the position delta, the payload size, and the position size and CRC.
  d  terms of df <= R: no record, postings, or positions; a row-ID list (varint deltas) replaces them (R = 1, 2, 4, 8).
     Counted on top of a, b, c1, c2 (what is left to save from the shrunk record).
"""
import bisect, json, re, struct, subprocess, sys

HEADER = 24


def varint(b, i):
    v = s = 0
    while True:
        x = b[i]; i += 1
        v |= (x & 127) << s; s += 7
        if x < 128:
            return v, i


def vlen(n):
    return max(1, (n.bit_length() + 6) // 7)


def parse_file(path, terms_bin):
    b = open(path, "rb").read()
    out = subprocess.run([terms_bin, path], capture_output=True, text=True, check=True).stdout
    # offsets are relative to the bare segment (header stripped) if the object carries the 24-byte header
    ver = struct.unpack_from("<I", b, len(b) - 72 + 8)[0]
    lo, mo, do = struct.unpack_from("<QQQ", b, len(b) - 72 + 32)
    terms = []
    for line in out.splitlines():
        bi, text, df, off = line.rsplit("\t", 3)
        terms.append((int(bi), text, int(df), int(off)))
    return b, terms, (lo, mo, do)


def chunk_table(b, do):
    end = len(b) - 72
    for k in range(do, do + 64):
        try:
            n, = struct.unpack_from("<I", b, k); i = k + 4; chunks = []
            for _ in range(n):
                l, = struct.unpack_from("<I", b, i); i += 4 + l
                base, blen, _crc = struct.unpack_from("<QII", b, i); i += 16
                chunks.append((base, blen))
            if i == end:
                return chunks
        except struct.error:
            pass
    raise ValueError("no chunk index")


def measure(path, terms_bin, queries):
    b, terms, (lo, mo, do) = parse_file(path, terms_bin)
    chunks = chunk_table(b, do)
    # offsets from the example are bare-segment offsets; b is the stored object (24-byte header in front)
    shift = int(__import__("os").environ.get("TF1_SHIFT", HEADER))
    nb = len(chunks)
    old = [0] * nb; saved = {k: [0] * nb for k in ("a_size", "a_rcrc", "a_bcrc", "b_pad", "c1_off", "c1_pos", "c2", "d1", "d2", "d4", "d8")}
    firsts = [None] * nb
    secs = dict(terms=0, blocks=0, positions_total=0)
    first_pos = {}
    parsed = []
    for bi, text, df, off in terms:
        if firsts[bi] is None:
            firsts[bi] = text
        o = off + shift
        rs, = struct.unpack_from("<I", b, o)
        pos0 = struct.unpack_from("<Q", b, o + 12)[0]
        j = o + 20; stop = o + rs - 4
        blocks = []
        while j < stop:
            vals = []
            for _ in range(6):
                v, j = varint(b, j); vals.append(v)
            j += 8
            blocks.append(vals)  # first, last-first, max_tf, min_length, size, positions_size
        n = len(blocks)
        short = n <= 32
        payload = sum(v[4] for v in blocks) if short else 0
        first_pos.setdefault(bi, pos0)
        parsed.append((bi, text, df, rs, pos0, blocks, short, payload, o))
    # padding per bundle
    for bi, (base, blen) in enumerate(chunks):
        d, r = struct.unpack_from("<II", b, base + shift)
        old[bi] = blen
        saved["b_pad"][bi] = r - d
    rows_of = {}
    for bi, text, df, rs, pos0, blocks, short, payload, o in parsed:
        n = len(blocks)
        saved["a_size"][bi] += 4
        saved["a_rcrc"][bi] += 4
        if short:
            saved["a_bcrc"][bi] += 4 * n
            saved["c1_off"][bi] += 8
        # position offset 8 bytes -> varint of delta from the bundle's first position offset
        saved["c1_pos"][bi] += 8 - vlen(pos0 - first_pos[bi]) if False else 0
        saved["c1_pos"][bi] += 8 - vlen(abs(pos0 - first_pos[bi]))
        if n == 1:
            f, ld, mt, ml, sz, ps = blocks[0]
            # keep: first (row in the payload head, as varint of first), drop last-first, max_tf, min_length
            saved["c2"][bi] += vlen(ld) + vlen(mt) + vlen(ml) - 0  # first stays; derive the rest
        # (d): row-id list instead of record+payload+positions
        for R in (1, 2, 4, 8):
            if df <= R and n == 1:
                f, ld, mt, ml, sz, ps = blocks[0]
                # payload: tail encoding (delta varints and tf varints, first delta omitted); recover deltas ~ sz - df tf bytes
                rows_bytes = vlen(f) + max(0, sz - df)  # first row absolute + (df-1) delta varints (tf bytes ~1 each)
                # current stored: record + payload; new: row list. Positions bytes also drop (outside the bundle).
                cur = (vlen(abs(pos0 - first_pos[bi])) + vlen(sz) + vlen(ps) + 4 + vlen(f)) + sz  # the record after a, b, c1, c2
                saved[f"d{R}"][bi] += cur - rows_bytes - vlen(df) * 0
    # per-variant segment totals
    tot = lambda k: sum(saved[k])
    seg = dict(size=len(b), bundles=sum(old), **{k: tot(k) for k in saved})
    # positions bytes dropped by (d): per R, positions_size of eligible terms (+ crc/offset accounted in the record)
    for R in (1, 2, 4, 8):
        seg[f"d{R}_positions"] = sum(bl[0][5] for bi, t, df, rs, p0, bl, sh, pl, o in parsed if df <= R and len(bl) == 1)
    seg["d_terms"] = {R: sum(1 for p in parsed if p[2] <= R and len(p[5]) == 1) for R in (1, 2, 4, 8)}
    # routing
    tdf = {}
    for bi, text, df, rs, pos0, blocks, short, payload, o in parsed:
        tdf[text] = (bi, df, rs + payload, len(blocks))
    return seg, old, saved, firsts, tdf, parsed


def main():
    terms_bin, work, first, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    qs = [re.findall(r"\w+", w["request"]["rank_by"][2].lower()) for w in json.load(open(work))[first:first + n]]
    tot = {}
    segs = []
    per_q = [dict(old=0, a=0, b=0, c1=0, c2=0, rare={1: 0, 2: 0, 4: 0, 8: 0}) for _ in qs]
    for path in sys.argv[5:]:
        seg, old, saved, firsts, tdf, parsed = measure(path, terms_bin, qs)
        segs.append(seg)
        for k, v in seg.items():
            if isinstance(v, int):
                tot[k] = tot.get(k, 0) + v
        for qi, q in enumerate(qs):
            touched = set()
            for t in q:
                bi = max(0, bisect.bisect_right(firsts, t) - 1)
                touched.add(bi)
                e = tdf.get(t)
                if e:
                    for R in (1, 2, 4, 8):
                        if e[1] <= R and e[3] == 1:
                            per_q[qi]["rare"][R] += 1
            for bi in touched:
                o = old[bi]
                a = saved["a_size"][bi] + saved["a_rcrc"][bi] + saved["a_bcrc"][bi]
                bb = a + saved["b_pad"][bi]
                c1 = bb + saved["c1_off"][bi] + saved["c1_pos"][bi]
                c2 = c1 + saved["c2"][bi]
                pq = per_q[qi]
                pq["old"] += o; pq["a"] += o - a; pq["b"] += o - bb; pq["c1"] += o - c1; pq["c2"] += o - c2
    size = tot["size"]
    pct = lambda x: f"{x / 1e6:8.2f} MB {100 * x / size:5.1f}%"
    print("text segment bytes", size, "dictionary bundles", tot["bundles"])
    a = tot["a_size"] + tot["a_rcrc"] + tot["a_bcrc"]
    rows = [("a record size word", tot["a_size"]), ("a record CRC", tot["a_rcrc"]), ("a short-term block CRCs", tot["a_bcrc"]),
            ("b FST padding", tot["b_pad"]), ("c1 implicit posting offset (short terms)", tot["c1_off"]),
            ("c1 position offset as a varint delta", tot["c1_pos"]), ("c2 single-block bounds derived", tot["c2"])]
    for name, v in rows:
        print(f"  {name:45s} {pct(v)}")
    cum = 0
    for label, keys in (("a", ["a_size", "a_rcrc", "a_bcrc"]), ("a+b", ["a_size", "a_rcrc", "a_bcrc", "b_pad"]),
                        ("a+b+c1", ["a_size", "a_rcrc", "a_bcrc", "b_pad", "c1_off", "c1_pos"]),
                        ("a+b+c1+c2", ["a_size", "a_rcrc", "a_bcrc", "b_pad", "c1_off", "c1_pos", "c2"])):
        print(f"cumulative {label:10s} {pct(sum(tot[k] for k in keys))}")
    for R in (1, 2, 4, 8):
        print(f"d df<={R}: {tot[f'd{R}']/1e6:.2f} MB bundle bytes + {tot[f'd{R}_positions']/1e6:.2f} MB positions, terms {sum(s['d_terms'][R] for s in segs)}")
    print("per cold query dictionary bundle bytes (p50 / mean / p90):")
    import statistics
    for k in ("old", "a", "b", "c1", "c2"):
        v = sorted(p[k] for p in per_q)
        print(f"  {k:3s} p50 {v[len(v)//2]/1e3:8.1f} KB  mean {statistics.mean(v)/1e3:8.1f} KB  p90 {v[int(len(v)*.9)]/1e3:8.1f} KB  ratio {statistics.mean(v)/statistics.mean(p['old'] for p in per_q):.3f}")
    for R in (1, 2, 4, 8):
        v = sorted(p["rare"][R] for p in per_q)
        print(f"  query terms with df<={R} (docs to retokenize): mean {statistics.mean(v):.2f} p90 {v[int(len(v)*.9)]} max {v[-1]}; queries with any: {sum(1 for x in v if x)}")


main()
