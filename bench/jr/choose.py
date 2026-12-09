"""JR4: pick a dataset's opponent as the turbopuffer model with the best dev nDCG@10 (config B runs), and record it in opponents.json."""
import json, sys
import common as C

ds = sys.argv[1]
best = max(((json.loads(p.read_text())["ndcg@10"], p.name) for p in (C.WORK / "runs" / ds / "dev").glob("tpuf-*-bm25-d50-inst.json")))
scores = {p.name: round(json.loads(p.read_text())["ndcg@10"], 4) for p in (C.WORK / "runs" / ds / "dev").glob("tpuf-*-bm25-d50-inst.json")}
model = best[1].removeprefix("tpuf-").removesuffix("-bm25-d50-inst.json").replace("_", "/", 1)
f = C.WORK / "opponents.json"
o = json.loads(f.read_text()) if f.exists() else {}
o[ds] = model
f.write_text(json.dumps(o, indent=1))
print(ds, "dev:", scores, "->", model)
