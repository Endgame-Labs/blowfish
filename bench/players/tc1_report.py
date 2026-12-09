import json,sys,statistics as st
rows=[json.loads(l) for l in open(sys.argv[1])]
runs={}
for r in rows: runs.setdefault(r["label"],{})[r["phase"]]=r
print("label | build q/s id,hyd | build p90 id | build Minstr/q id | steady q/s id,hyd | steady p90 id,hyd | steady Minstr id | tier builds at done | graph wait | bursts after-build (n, median q/s)")
for lab,p in runs.items():
    d,s=p["during"],p.get("steady")
    if not s: continue
    b=s.get("bursts",[])
    # bursts while build count is rising = the replay window: builds increased vs previous burst
    churn=[q for i,(t,q,n) in enumerate(b) if i and n>b[i-1][2]]
    quiet=[q for i,(t,q,n) in enumerate(b) if i and n==b[i-1][2] and t>60]
    print(lab,"|",d["q16_id"]["qps"],d["q16_hydrated"]["qps"],"|",d["latency_id"]["p90"],"|",round(d["q16_id"]["instr_per_query"]/1e6,1),"|",s["q16_id"]["qps"],s["q16_hydrated"]["qps"],"|",s["latency_id"]["p90"],s["latency_hydrated"]["p90"],"|",round(s["q16_id"]["instr_per_query"]/1e6,1),"|",s["counters_graph_done"].get("blowfish_warm_tier_builds_total"),"|",s["graph_wait_s"],"|",len(churn),round(st.median(churn),1) if churn else None, "| quiet",len(quiet),round(st.median(quiet),1) if quiet else None)
