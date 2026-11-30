# /// script
# requires-python = ">=3.12"
# ///
"""Round C49: summarize the WAL-side waves of one traced cold query (stdin: stderr of a harness run with
BF_TRACE_READS=1 BF_TRACE_STAGES=1). Prints, in ms from query start, when the manifest, the WAL listings,
the slot reads, and the payload reads started and ended, and when the query ended."""
import re, sys

start = end = None
reads = []
for line in sys.stdin:
    if m := re.match(r"STAGE_TIME query_start (\d+)", line):
        start = int(m[1]) / 1000
    elif m := re.match(r"STAGE_TIME query_end (\d+)", line):
        end = int(m[1]) / 1000
    elif m := re.match(r"TRACE_READ (\S+) \d+ \d+ \d+ (\d+) (\d+)", line):
        key, stop, dur = m[1], int(m[2]), int(m[3])
        kind = ("manifest" if "manifest" in key else "slot" if "/wal/" in key else
                "payload" if "/wal-data/" in key else None)
        if kind:
            reads.append((kind, stop - dur - start, stop - start))
by = {}
for kind, a, b in reads:
    by.setdefault(kind, []).append((a, b))
out = []
for kind, xs in by.items():
    out.append(f"{kind}[{len(xs)}] {min(a for a, _ in xs):.0f}-{max(b for _, b in xs):.0f}")
print("  ".join(out), f" query {end - start:.0f}")
