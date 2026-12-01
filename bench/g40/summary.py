"""Round G40: per-cutover phases and client numbers for one or more LABEL-timeline.jsonl files.
Usage: python3 summary.py FILE... (each from cutover.py). Build = install to the first poll that shows a calibration
(graph built); calibration = graph built to serving. p90 is the mean of the 10-second windows (as phases.py)."""
import json, sys


def mean(xs):
    return sum(xs) / len(xs) if xs else float("nan")


for path in sys.argv[1:]:
    rows = [json.loads(l) for l in open(path)]
    polls = [r for r in rows if r["kind"] == "poll" and "graphs" in r]
    drives = [r for r in rows if r["kind"] == "drive" and "p50" in r]
    installs = sorted(set(r["t"] for r in rows if r["kind"] == "installed"))
    serving = sorted(set(r["t"] for r in rows if r["kind"] == "serving"))
    print(path)
    for n, t0 in enumerate(installs[:2], 1):
        built = next((p["t"] for p in polls if p["t"] > t0 and any(g["cal"] for g in p["graphs"])), None)
        served = next((t for t in serving if t > t0), None)
        if built is None or served is None:
            print(f"  cutover {n}: installed {t0}, built {built}, serving {served} (incomplete)")
            continue
        win = lambda a, b: [d for d in drives if a <= d["t"] <= b]
        build, cal = win(t0, built), win(built, served)
        both, after = win(t0, served), win(served + 10, served + 100)
        print(f"  cutover {n}: install to serving {served - t0:.0f}s = build {built - t0:.0f}s + calibration {served - built:.0f}s")
        print(f"    p90 ms: build {mean([d['p90'] for d in build]):.1f}, calibration {mean([d['p90'] for d in cal]):.1f}, "
              f"whole window {mean([d['p90'] for d in both]):.1f}, after serving {mean([d['p90'] for d in after]):.1f}")
        print(f"    recall@10 in window {mean([d['recall'] for d in both]):.4f}, after serving {mean([d['recall'] for d in after]):.4f}; "
              f"peak RSS in window {max(d['rss_mib'] for d in both)} MiB; q/s in window {mean([d['qps'] for d in both]):.0f}")
