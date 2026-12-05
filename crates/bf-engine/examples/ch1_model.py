"""Round CH1 step 1: model hedge trigger delays on the hedge-off rerank waves. Input: PREFIX.jsonl + PREFIX.err from
`cb1_cold` runs with BF_HEDGE_BUDGET=0 and BF_TRACE_READS=1 (cr1_trace.patch applied). The wave is the `ann.*` GETs of at
most 1 MiB in queries 41-100. Each read keeps its measured issue time and duration; a hedge sent after `h` ms takes a
duration drawn from the pooled durations of the wave GETs (the same store, same size class). Prints wave end p50/p90 and
extra GETs for fixed delays and for quantile-of-wave delays. Standard library only. Usage: ch1_model.py PREFIX..."""
import json, sys, random, statistics as st
random.seed(7)
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(len(v) * q))]
waves = []
for pre in sys.argv[1:]:
    qs = [q for q in map(json.loads, open(pre + '.jsonl')) if q.get('pass') == 'cold']
    G = []
    for l in open(pre + '.err'):
        p = l.split()
        if p and p[0] == 'TRACE_READ' and len(p) >= 9 and '/ann.' in p[1]:
            a, b, ln, endms, dur, s, fb = map(int, p[2:9])
            if b - a <= 1 << 20 and b > a: G.append((s / 1000, dur, fb / 1000, b - a))
    for i, q in enumerate(qs):
        if i < 40: continue
        t0 = q['t0_us'] / 1000; t1 = t0 + q['ms'] + 5
        gs = sorted(g for g in G if t0 <= g[0] <= t1)
        if len(gs) >= 5: waves.append(([(g[0] - t0, g[2] if g[2] > 0 else g[1]) for g in gs], q['ms']))
pool = [d for w, _ in waves for _, d in w]
print('waves', len(waves), 'GETs', len(pool), 'pooled dur p50/p75/p90/p99', [round(pct(pool, x), 1) for x in (.5, .75, .9, .99)])
def run(delay_of, name, own=False):
    ends, extra, n = [], 0, 0
    for _ in range(20):
        for w, _q in waves:
            lat = sorted(d for _, d in w)
            e = 0
            for s, d in w:
                h = delay_of(lat)
                n += 1
                if d > h:
                    extra += 1; d2 = h + random.choice([x for _, x in w] if own else pool); e = max(e, s + min(d, d2))
                else: e = max(e, s + d)
            ends.append(e)
    print(f'{name:34s} wave end p50 {st.median(ends):6.1f} p90 {pct(ends, .9):6.1f}  extra GETs {extra / n * 100:5.1f}%')
    return st.median(ends), pct(ends, .9), extra / n
print('measured, no hedge: wave end p50 %.1f p90 %.1f' % (st.median(max(s + d for s, d in w) for w, _ in waves), pct([max(s + d for s, d in w) for w, _ in waves], .9)))
for own in (False, True):
    print('--- hedge duration drawn from', 'the wave\'s own durations (correlated)' if own else 'the pooled durations (independent)')
    for h in (0, 15, 25, 28, 30, 32, 35, 40, 50, 60): run(lambda lat, h=h: h, f'fixed {h} ms', own)
    for q in (.5, .7, .75, .9): run(lambda lat, q=q: lat[min(len(lat) - 1, int(len(lat) * q))], f"wave own p{int(q*100)} latency", own)
    sf = sorted(pool)
    for q in (.5, .75, .9): run(lambda lat, q=q: sf[int(len(sf) * q)], f'store running p{int(q*100)}', own)
