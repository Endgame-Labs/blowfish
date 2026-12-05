"""Round CR1: model the late cold ANN rerank wave from `BF_TRACE_READS` output (needs cr1_trace.patch applied and
the `t0_us` field in cb1_cold output). Reads out1..3.jsonl and trace1..3.txt from the current directory. Prints the
wave profile, rank correlations of GET duration, and what reordering the wave could save. Standard library only."""
import json,statistics as st
def rank(x):
    o=sorted(range(len(x)),key=lambda i:x[i]); r=[0]*len(x)
    for k,i in enumerate(o): r[i]=k
    return r
def spearman(a,b):
    if len(a)<3: return 0
    ra,rb=rank(a),rank(b); ma=st.mean(ra); mb=st.mean(rb)
    num=sum((x-ma)*(y-mb) for x,y in zip(ra,rb)); den=(sum((x-ma)**2 for x in ra)*sum((y-mb)**2 for y in rb))**.5
    return num/den if den else 0
waves=[]
for r in (1,2,3):
    qs=[q for q in map(json.loads,open(f'out{r}.jsonl')) if q.get('pass')=='cold']
    G=[]
    for l in open(f'trace{r}.txt'):
        p=l.split()
        if p[0]!='TRACE_READ' or len(p)<9: continue
        a,b,ln,endms,dur,s,fb=map(int,p[2:9]); G.append(dict(s=s,fb=fb/1000,dur=dur,size=b-a,path=p[1],off=a,ln=ln))
    for i,q in enumerate(qs):
        if i<40: continue
        t0=q['t0_us']; t1=t0+q['ms']*1000
        gs=[g for g in G if t0<=g['s']<=t1 and g['size']>0 and 'ann-dir' not in g['path']]
        if len(gs)<10: continue
        gs.sort(key=lambda g:g['s']); s0=gs[0]['s']
        for k,g in enumerate(gs): g['iss']=(g['s']-s0)/1000; g['k']=k; g['end']=g['iss']+g['dur']; g['obj']=g['path'].rsplit('/',1)[-1]
        waves.append((r,i,q['ms'],(s0-t0)/1000,gs))
print('waves',len(waves))
def p(v,q): v=sorted(v); return v[min(len(v)-1,int(len(v)*q))]
for name,f in [('GETs',lambda w:len(w[4])),('MB',lambda w:sum(g['size'] for g in w[4])/1e6),('wave start ms',lambda w:w[3]),
  ('issue spread ms',lambda w:max(g['iss'] for g in w[4])),('wave end ms (last GET end)',lambda w:max(g['end'] for g in w[4])),
  ('query ms',lambda w:w[2]),('max dur',lambda w:max(g['dur'] for g in w[4])),('median dur',lambda w:st.median(g['dur'] for g in w[4])),
  ('median fb ms',lambda w:st.median(g['fb'] for g in w[4])),('distinct objs',lambda w:len({g['obj'] for g in w[4]})),
  ('median size KB',lambda w:st.median(g['size'] for g in w[4])/1024),('max size KB',lambda w:max(g['size'] for g in w[4])/1024)]:
    v=[f(w) for w in waves]; print(f'{name:28s} p50 {st.median(v):8.2f} p90 {p(v,.9):8.2f}')
# correlations (within-wave spearman, averaged)
for key in ('size','k','off'):
    c=[spearman([g[key] for g in w[4]],[g['dur'] for g in w[4]]) for w in waves]
    print('spearman dur~',key,round(st.mean(c),3))
# is the slowest GET special?
big=[max(w[4],key=lambda g:g['dur']) for w in waves]
print('slowest GET: median size KB',st.median(g['size'] for g in big)/1024,'median issue rank frac',st.median(g['k']/len(w[4]) for g,w in zip(big,waves)))
# model: all issued at t=0 (best reorder can do): end = max dur
obs=[max(g['end'] for g in w[4]) for w in waves]; ideal=[max(g['dur'] for g in w[4]) for w in waves]
gain=[(o-i) for o,i in zip(obs,ideal)]
print('obs-ideal ms p50',st.median(gain),'p90',p(gain,.9),'as % of query ms p50',st.median(g/w[2]*100 for g,w in zip(gain,waves)))
# dur by object
from collections import defaultdict
d=defaultdict(list)
for w in waves:
    for g in w[4]: d[g['obj']].append(g['dur'])
top=sorted(d.items(),key=lambda kv:-len(kv[1]))[:6]
for o,v in top: print(o[:40],len(v),'median',st.median(v),'p90',p(v,.9))
# size buckets
b=defaultdict(list)
for w in waves:
    for g in w[4]: b[min(7,int(g['size']//65536))].append(g['dur'])
for k in sorted(b): print('size bucket',k*64,'KB+',len(b[k]),'median dur',st.median(b[k]),'p90',p(b[k],.9))
print('---- one query timeline')
w=[w for w in waves if 55<w[2]<70][3]
print(w[0],w[1],w[2],'ms; wave start',w[3])
for g in w[4]: print(f"iss {g['iss']:7.2f} fb {g['fb']:6.1f} dur {g['dur']:4d} end {g['end']:7.1f} size {g['size']//1024:6d}KB {g['obj'][:12]} off {g['off']}")
print('---- main-wave model')
res=[]
for r,i,ms,ws,gs in waves:
    # main wave: first cluster, GETs < 1MB, issued within 5 ms of the first
    m=[g for g in gs if g['iss']<5 and g['size']<=1<<20]
    if len(m)<8: continue
    slots=sorted(g['iss'] for g in m)
    obs=max(g['end'] for g in m)
    ideal_oracle=max(g['dur'] for g in m)  # all at t=0
    # expected-cost order: size desc then offset desc (far into object)
    order=sorted(range(len(m)),key=lambda j:(-m[j]['size'],-m[j]['off']))
    mod=max(slots[rk]+m[j]['dur'] for rk,j in enumerate(order))
    # oracle order: longest dur first
    order=sorted(range(len(m)),key=lambda j:-m[j]['dur'])
    orc=max(slots[rk]+m[j]['dur'] for rk,j in enumerate(order))
    res.append((len(m),max(slots),obs,mod,orc,ideal_oracle,ms))
print('main waves',len(res))
for name,idx in (('GETs',0),('issue spread ms',1),('observed wave end',2),('size-desc model end',3),('oracle-order end',4),('all-at-0 bound',5),('query ms',6)):
    v=[x[idx] for x in res]; print(f'{name:22s} p50 {st.median(v):7.2f} p90 {p(v,.9):7.2f}')
print('model gain % of wave end (p50):',round(st.median((x[2]-x[3])/x[2]*100 for x in res),2),' oracle-order gain %:',round(st.median((x[2]-x[4])/x[2]*100 for x in res),2))
print('mean wave-end gain size-desc ms',round(st.mean(x[2]-x[3] for x in res),2),'oracle',round(st.mean(x[2]-x[4] for x in res),2),'mean obs',round(st.mean(x[2] for x in res),1))
print('---- slow GETs')
allm=[g for r,i,ms,ws,gs in waves for g in gs if g['iss']<5 and g['size']<=1<<20]
slow=[g for g in allm if g['dur']>=60]
print('GETs',len(allm),'>=60ms:',len(slow),round(len(slow)/len(allm)*100,1),'%')
print('slow: median fb',st.median(g['fb'] for g in slow),'median dur-fb',st.median(g['dur']-g['fb'] for g in slow),'median size KB',st.median(g['size'] for g in slow)/1024)
print('all: median fb',st.median(g['fb'] for g in allm),'median dur-fb',st.median(g['dur']-g['fb'] for g in allm))
ws=[sum(1 for g in gs if g['iss']<5 and g['size']<=1<<20 and g['dur']>=60) for r,i,ms,_,gs in waves]
print('waves with >=1 slow GET',sum(1 for x in ws if x>0),'of',len(ws))
