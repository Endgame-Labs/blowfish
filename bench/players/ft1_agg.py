"""FT1: per-start maxima of the awaits timed inside search_unreported (needs the temporary timer patch described in docs/benchmarks.md, Round FT1). Reads tr/{h,b}1..8 .out/.err."""
import json,sys,collections
for pre in "hb":
    print("shape", "hybrid" if pre=="h" else "bm25")
    for i in range(1,9):
        f=f"tr/{pre}{i}"
        outs=[json.loads(l) for l in open(f+".out") if l.startswith("{")]
        q=[o for o in outs if "t0_us" in o][0]; t0=q["t0_us"]; t1=t0+q["ms"]*1000
        mx=collections.defaultdict(float); sm=collections.defaultdict(float)
        for l in open(f+".err"):
            if l.startswith("SU "):
                p=l.split(); us=int(p[2]); end=int(p[5])
                if t0<=end<=t1: mx[p[1]]=max(mx[p[1]],us/1e3); sm[p[1]]+=us/1e3
        print(f"  q0 {q['ms']:6.0f}ms snap={q['snapshot_ms']:4.0f} exec={q['exec_ms']:4.0f} | max lengths={mx['lengths']:5.1f} lookup={mx['lookup']:5.1f} load={mx['load']:4.1f} dense={mx['dense']:5.1f} | bound(len+lookup+load)={mx['lengths']+mx['lookup']+mx['load']:5.1f}")
