# /// script
# dependencies = []
# ///
"""Round G36: attribute a macOS `sample` call graph to layers.

Usage: g36_sample.py SAMPLE.txt [NAME=REGEX ...]
Parses the call graph, counts busy samples (the leaves that are not parked: `__psynch_cvwait`, `kevent`,
`__semwait_signal`, `mach_msg`, `__workq_kernreturn`), then prints for each NAME the inclusive busy samples
of the topmost frames whose symbol matches REGEX (a node under another match of the same NAME is not counted
twice), as a share of busy samples. Without arguments it uses the default layer list below, and also prints the
top 25 self-time leaf symbols.
"""
import re, sys, collections

IDLE = re.compile(r"__psynch_cvwait|kevent|__semwait_signal|mach_msg|__workq_kernreturn|__ulock_wait|_pthread_cond_wait$")
DEFAULT = {
    "walk": r"search_prefetched|candidates_with_norms|HotGraph",
    "json_parse": r"serde_json|fastvec|FastJson|FastBody|VectorArg|Element",
    "rerank": r"rerank_cosine|rerank_with_norms|try_join_all|measure_phase|extend_f16|check_crc|crc32",
    "crc": r"crc32|check_crc",
    "ids_path": r"query_ids|ids_path",
    "observe": r"Cache.*observe|prune_locked|KeyRef",
    "thread_cpu": r"thread_cpu|clock_gettime|thread_info",
    "mapped_read": r"Mapped|mapped_read|read_batch_sparse|moka",
    "metrics": r"metrics|recorder|histogram|Counter",
    "tokio_http": r"hyper|axum|tower|h1::",
    "response_write": r"write_id_rows|writev|__sendto|sendmsg|write_json",
    "alloc": r"jemalloc|je_|malloc|free|memmove|memcpy",
    "probe": r"WalProbe|Storage.*head|wal_probe|stat",
}
path, *specs = [a for a in sys.argv[1:] if a not in ("--partition", "--leaves", "--callers")]
layers = dict(s.split("=", 1) for s in specs) or DEFAULT
lines = open(path, errors="replace").read().split("\n")
start = next(i for i, l in enumerate(lines) if l.startswith("Call graph:")) + 1
node = re.compile(r"^([ +!:|]*?)(\d+) (.*)$")
stack = []  # (depth, name, count, children_total_index)
nodes = []  # dict(depth, name, count, parent, children)
for l in lines[start:]:
    if l.startswith("Total number in stack") or l.startswith("Sort by top"):
        break
    m = node.match(l)
    if not m:
        continue
    depth, count, name = len(m.group(1)), int(m.group(2)), m.group(3)
    while stack and nodes[stack[-1]]["depth"] >= depth:
        stack.pop()
    n = dict(depth=depth, name=name, count=count, parent=stack[-1] if stack else None, kids=0)
    if stack:
        nodes[stack[-1]]["kids"] += count
    nodes.append(n)
    stack.append(len(nodes) - 1)
busy = 0
selfs = collections.Counter()
for i, n in enumerate(nodes):
    own = n["count"] - n["kids"]
    if own <= 0:
        continue
    if IDLE.search(n["name"]):
        continue
    busy += own
    selfs[re.sub(r"\s+\+\s+\d+\s+\[0x[0-9a-f]+\].*", "", n["name"])[:110]] += own
print(f"busy samples: {busy}")


def chain(i):
    while i is not None:
        yield i
        i = nodes[i]["parent"]


# Inclusive busy count per node: busy own counts of the node and all descendants.
incl = [0] * len(nodes)
for i, n in enumerate(nodes):
    own = n["count"] - n["kids"]
    if own > 0 and not IDLE.search(n["name"]):
        for j in chain(i):
            incl[j] += own
PARTITION = [
    ("walk", r"search_prefetched|candidates_with_norms"),
    ("rerank: crc", r"crc32fast|check_crc"),
    ("rerank: f16 decode and distance", r"extend_f16|CosineQuery|distance_unchecked|bf_vector8distance"),
    ("rerank: mapped read", r"Mapped|mapped_read|read_vectors|read_batch_sparse|moka|ObjectReader|RangeReader"),
    ("rerank: the rest (plan, futures, maps)", r"rerank_cosine_candidates|rerank_with_norms|try_join_all|measure_phase|ranked_rows"),
    ("json parse", r"serde_json|8bf_types3ast|from_slice|FastBody|fastvec"),
    ("ids_path: heat observe", r"Cache7observe|prune_locked"),
    ("ids_path: wal probe", r"WalProbe|wal_probe|Storage.*head"),
    ("ids_path: thread_cpu", r"thread_cpu|clock_gettime|thread_info"),
    ("ids_path: the rest", r"query_ids|ids_path|search_ids|search_entry"),
    ("response write and socket", r"writev|__recvfrom|__sendto|kevent|write_id_rows"),
    ("swtch_pri (yield spin)", r"swtch_pri"),
]
part = collections.Counter()
for i, n in enumerate(nodes):
    own = n["count"] - n["kids"]
    if own <= 0 or IDLE.search(n["name"]):
        continue
    for j in chain(i):
        hit = next((name for name, rx in PARTITION if re.search(rx, nodes[j]["name"])), None)
        if hit:
            part[hit] += own
            break
    else:
        part["other (hyper, tokio, axum, allocator outside the above)"] += own
if "--callers" in sys.argv[1:]:
    callers = collections.Counter()
    for i, n in enumerate(nodes):
        own = n["count"] - n["kids"]
        if own > 0 and "swtch_pri" in n["name"]:
            names = [re.sub(r"\s+\+\s+[\d,]+.*", "", nodes[j]["name"])[:100] for j in chain(n["parent"])]
            callers[" < ".join(names[:5])] += own
    for name, c in callers.most_common(8):
        print(f"{c:7d}  {name}")
    sys.exit()
if "--leaves" in sys.argv[1:]:
    under = collections.Counter()
    for i, n in enumerate(nodes):
        own = n["count"] - n["kids"]
        if own > 0 and not IDLE.search(n["name"]) and any(re.search(r"rerank_cosine_candidates|rerank_with_norms", nodes[j]["name"]) for j in chain(i)):
            under[re.sub(r"\s+\+\s+[\d,]+.*", "", n["name"])[:120]] += own
    for name, c in under.most_common(14):
        print(f"{c:7d}  {name}")
    sys.exit()
if "--partition" in sys.argv[1:]:
    for name, c in part.most_common():
        print(f"{c:7d} {100 * c / busy:5.1f}%  {name}")
    sys.exit()
for name, rx in layers.items():
    r = re.compile(rx)
    total = 0
    for i, n in enumerate(nodes):
        if r.search(n["name"]) and not any(r.search(nodes[j]["name"]) for j in chain(n["parent"])):
            total += incl[i]
    print(f"{name:16s} {total:7d} {100 * total / max(busy, 1):5.1f}%")
if not specs:
    print("\ntop self-time leaves:")
    for name, c in selfs.most_common(25):
        print(f"{c:7d} {100 * c / busy:5.1f}%  {name}")
