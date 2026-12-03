# Round W16 timeline: python3 w16_timeline.py SERVER.log (the server run with BF_TRACE_STAGES=1). One line per flush pass.
import re,sys,json
log=open(sys.argv[1]).read().splitlines()
passes=[];cur=None;last=None
for l in log:
    m=re.match(r"STAGE (idx [\w+-]+) (\d+) us",l)
    if m: last=(m[1],int(m[2]));continue
    m=re.match(r"STAGE_TIME (idx [\w+-]+) (\d+)",l)
    if m:
        name,t=m[1],int(m[2])/1e6
        if name=="idx lock+clone": cur={"start":t-last[1]/1e6};passes.append(cur)
        if cur is not None: cur[name]=t
prev=None;tot=dict(claim=0,build=0,dirs=0,pub=0);n=0
t0=passes[0]["start"]
for p in passes:
    if "idx done" not in p: continue
    gap=p["start"]-prev if prev else 0
    d=dict(pre=p["idx lock+clone"]-p["start"],claim=p["idx claim"]-p["idx lock+clone"],build=p["idx builds"]-p["idx live"],dirs=p["idx dirs"]-p["idx builds"],pub=p["idx publish"]-p["idx text_stats"],fin=p["idx done"]-p["idx publish"])
    print(f"start {p['start']-t0:6.1f} gap {gap:5.2f} "+" ".join(f"{k} {v:5.2f}" for k,v in d.items())+f" total {p['idx done']-p['start']:5.2f}")
    prev=p["idx done"]
    n+=1
    for k in("pre","claim","build","dirs","pub","fin"): tot[k]=tot.get(k,0)+d[k]
    tot["gap"]=tot.get("gap",0)+gap
print(n,{k:round(v,1) for k,v in tot.items()})
