"""Round CH1: summarize the rerank wave of late cold ANN queries from `cb1_cold` output plus `BF_TRACE_READS`
`TRACE_HEDGE` lines (stderr). Usage: ch1_hedge.py OUTPREFIX... (reads PREFIX.jsonl and PREFIX.err). Per start it takes
queries 41-100 (late cold), and the wave is the hedged reads of at most 1 MiB on `ann.*` objects. Prints wave
GET counts, wave end (ms from the query start) p50/p90, hedges fired, and hedge outcomes. Standard library only."""
import json, sys, statistics as st
def pct(v, q):
    v = sorted(v); return v[min(len(v) - 1, int(len(v) * q))] if v else float('nan')
rows = []
for pre in sys.argv[1:]:
    qs = [q for q in map(json.loads, open(pre + '.jsonl')) if q.get('pass') == 'cold']
    G = []
    for l in open(pre + '.err'):
        p = l.split()
        if p and p[0] == 'TRACE_HEDGE' and len(p) >= 11 and '/ann.' in p[1]:
            ln, end, el, after = int(p[3]), int(p[4]), int(p[5]), int(p[6])
            if ln <= 1 << 20: G.append(dict(end=end, el=el, after=after, sib=int(p[7]), done=int(p[8]), q=int(p[9]), timer=int(p[10])))
    for i, q in enumerate(qs):
        if i < 40: continue
        t0 = q['t0_us'] / 1000; t1 = t0 + q['ms'] + 5
        gs = [g for g in G if t0 <= g['end'] <= t1]
        if len(gs) < 5: continue
        rows.append(dict(ms=q['ms'], n=len(gs), wend=max(g['end'] for g in gs) - t0, hedged=sum(g['after'] >= 0 for g in gs),
                         gs=gs, t0=t0))
def show(name, f):
    v = [f(r) for r in rows]; print(f'{name:34s} p50 {st.median(v):8.1f} p90 {pct(v, .9):8.1f} mean {st.mean(v):8.1f}')
print('queries', len(rows))
show('query ms', lambda r: r['ms']); show('wave GETs', lambda r: r['n']); show('wave end ms', lambda r: r['wend'])
show('hedges per wave', lambda r: r['hedged'])
H = [g for r in rows for g in r['gs'] if g['after'] >= 0]; N = sum(r['n'] for r in rows)
print('hedged share of wave GETs', round(len(H) / N * 100, 1), '%')
if H:
    print('hedge fired after ms: p50', st.median(g['after'] for g in H), 'p90', pct([g['after'] for g in H], .9))
    print('hedged read total ms: p50', st.median(g['el'] for g in H), 'p90', pct([g['el'] for g in H], .9))
    print('siblings/done at hedge: p50', st.median(g['sib'] for g in H), st.median(g['done'] for g in H), 'timer share', sum(g['timer'] for g in H) / len(H))
S = [g for r in rows for g in r['gs'] if g['el'] >= 60]
print('wave reads taking >=60ms total:', len(S), 'of', N, f'({len(S)/N*100:.1f}%)', 'hedged among them', sum(g['after'] >= 0 for g in S))
U = [g for g in S if g['after'] < 0]
print('slow (>=60ms) UNHEDGED reads:', len(U))
for g in sorted(U, key=lambda g: g['el'])[::max(1, len(U) // 12)]:
    print('  el', g['el'], 'siblings', g['sib'], 'done', g['done'], 'p70_ms', g['q'] / 1000, 'timer', g['timer'])
Hh = [g for g in S if g['after'] >= 0]
print('slow hedged: after p50', st.median(g['after'] for g in Hh) if Hh else None, 'el p50', st.median(g['el'] for g in Hh) if Hh else None)
from collections import Counter
print('hedged: remaining after hedge (el-after) p50/p75/p90', [pct([g['el'] - g['after'] for g in H], x) for x in (.5, .75, .9)])
HS = [g['el'] - g['after'] for g in H if g['el'] >= 60]
print('  among slow hedged: remaining after hedge p50/p90', st.median(HS), pct(HS, .9))
print('slow reads per wave (>=60ms):', sorted(Counter(sum(g['el'] >= 60 for g in r['gs']) for r in rows).items()))
print('waves with a read >=60ms:', sum(any(g['el'] >= 60 for g in r['gs']) for r in rows), 'of', len(rows))
