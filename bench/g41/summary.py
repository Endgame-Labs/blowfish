"""Round G41: per-cutover phases and client numbers for LABEL-timeline.jsonl files from cutover.py.
Usage: python3 summary.py FILE...  Install to serving = the first usable graph (the first pass's, when a graph
serves after its first pass); install to final = the last pass built. p90 is the mean of the 10-second windows."""
import json, sys


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    drives = [r for r in rows if r["kind"] == "drive" and "p50" in r]
    installs = sorted(set(r["t"] for r in rows if r["kind"] == "installed"))
    serving = sorted(set(r["t"] for r in rows if r["kind"] == "serving"))
    built = sorted(set(r["t"] for r in rows if r["kind"] == "built"))
    finals = sorted(set(r["t"] for r in rows if r["kind"] == "final"))
    print(path)
    first_built = next((t for t in built), None)
    pooled = []
    for n, t0 in enumerate(installs[:3], 1):
        served = next((t for t in serving if t > t0), None)
        last = next((t for t in built if t > t0), None)
        if served is None or last is None:
            print(f"  cutover {n}: installed {t0}, serving {served}, built {last} (incomplete)")
            continue
        win = lambda a, b: [d for d in drives if a <= d["t"] <= b]
        build, both, after_serv = win(t0, last), win(t0, max(served, last)), win(served + 10, served + 100)
        after_final = win(last + 20, last + 110)
        print(f"  cutover {n}: install to serving {served - t0:.0f}s, install to final graph {last - t0:.0f}s")
        print(f"    p90 ms: install to final {mean([d['p90'] for d in build]):.1f}, after serving {mean([d['p90'] for d in after_serv]):.1f}, "
              f"after final {mean([d['p90'] for d in after_final]):.1f}")
        print(f"    after final: {mean([d['qps'] for d in after_final]):.0f} q/s, {mean([d['cpu_us_per_query'] for d in after_final]):.0f} cpu us/query, "
              f"p50 {mean([d['p50'] for d in after_final]):.1f} ms; windows in install-to-final: {len(build)}")
        pooled.extend(d['p90'] for d in build)
        print(f"    recall@10: after serving {mean([d['recall'] for d in after_serv]):.4f}, after final {mean([d['recall'] for d in after_final]):.4f}; "
              f"peak RSS {max(d['rss_mib'] for d in both)} MiB; q/s window {mean([d['qps'] for d in both]):.0f}")
    print(f"  pooled p90 over every 10 s window from install to the final graph, three cutovers: {mean(pooled):.1f} ms ({len(pooled)} windows)")
