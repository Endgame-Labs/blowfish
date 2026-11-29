# /// script
# requires-python = ">=3.12"
# ///
"""Round TF1: dictionary-bundle bytes a cold BM25 query fetches, from real segments of any format 5 to 8.

usage: tf1_cold_bytes.py TERMS_BIN WORKLOAD.json FIRST N FILE...
Routes each query term (lowercased `\\w+`) to the bundle with the greatest first key at or below it (the chunk
index does the same), and sums the lengths of the distinct bundles per query over all FILEs (one text segment each)."""
import bisect, json, re, statistics, subprocess, sys

terms_bin, work, first, n = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
qs = [re.findall(r"\w+", w["request"]["rank_by"][2].lower()) for w in json.load(open(work))[first:first + n]]
segs = []
for path in sys.argv[5:]:
    out = subprocess.run([terms_bin, "--bundles", path], capture_output=True, text=True, check=True).stdout
    rows = [l.split("\t") for l in out.splitlines()]
    segs.append(([r[1] for r in rows], [int(r[2]) for r in rows]))
per = []
for q in qs:
    total = 0
    for firsts, lens in segs:
        touched = {max(0, bisect.bisect_right(firsts, t) - 1) for t in q}
        total += sum(lens[i] for i in touched)
    per.append(total)
v = sorted(per)
print(f"{len(segs)} segment(s), {len(qs)} queries: dictionary bytes per query p50 {v[len(v)//2]/1e3:.1f} KB  mean {statistics.mean(v)/1e3:.1f} KB  p90 {v[int(len(v)*.9)]/1e3:.1f} KB  total bundle bytes {sum(sum(l) for _, l in segs)/1e6:.2f} MB")
