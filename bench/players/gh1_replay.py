"""Round GH1: replay a heat driver log (bench/players/results/pl3/pl3-heat*.log) through the Heat gate,
as it was and as patched, and print when the build launches and the time to usable.

usage: uv run python gh1_replay.py LOG ROWS [RUN]   (RUN = 0-based run within a log that holds several)
"""
import json, math, sys

W, MIN_DWELL, DWELL, SHARE = 900.0, 60.0, 600.0, 0.25
PRIOR = 0.0003  # CPU s per row at 1,024 dims; the estimate scales with the dimensions (GH1c)


def runs(path):
    out, cur, last_t = [], [], -1
    for line in open(path):
        try:
            d = json.loads(line)
        except ValueError:
            continue
        if d["t"] <= last_t and cur:
            out.append(cur); cur = []
        last_t = d["t"]; cur.append(d)
    out.append(cur)
    return out


def replay(rows_log, rows, patched):
    """Per-second steps; each log interval's queries are spread evenly over it."""
    est = rows * (PRIOR if patched else 0.001)
    rate = spent = 0.0
    prev_q, prev_t, ivf = 0, 0, None
    for d in rows_log:
        g = d["graphs"][0]
        ivf = g["ivf_cpu_seconds"]
        n = d["queries"] - prev_q
        span = d["t"] - prev_t
        for s in range(prev_t + 1, d["t"] + 1):
            q = n / span
            rate = rate * math.exp(-1 / W) + q / W
            spent += q * ivf
            age = float(s)
            demand = rate / (1 - math.exp(-max(age, MIN_DWELL) / W)) if patched else rate
            # GH1c: the horizon is a day only for a rate watched for a whole dwell
            trust = min(1.0, age / DWELL) if patched else 1.0
            if (age >= DWELL or (age >= MIN_DWELL and spent >= est * SHARE)) and demand * 86400 * trust * ivf * 0.5 >= 2 * est:
                return s
        prev_q, prev_t = d["queries"], d["t"]
    return None


if __name__ == "__main__":
    log, rows = sys.argv[1], int(sys.argv[2])
    run = runs(log)[int(sys.argv[3]) if len(sys.argv) > 3 else 0]
    built = next(d["t"] for d in run if d["graphs"][0]["building"])
    usable = next(d["t"] for d in run if d["graphs"][0]["usable"])
    for name, patched in (("old", False), ("patched", True)):
        t = replay(run, rows, patched)
        print(f"{name:8s} launch {t} s; logged build started by {built} s, usable at {usable} s; "
              f"time to usable {None if t is None else t + usable - built} s")
