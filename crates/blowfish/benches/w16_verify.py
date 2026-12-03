import base64, json, struct, sys, urllib.request
port, out, bodies = sys.argv[1], sys.argv[2], sys.argv[3]
def q(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v2/namespaces/w2/query", json.dumps(body).encode(), {"content-type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=300).read())
first = json.load(open(f"{bodies}/000000000.json"))["upsert_columns"]
def vec(i): return list(struct.unpack("<1024f", base64.b64decode(first["vector"][i])))
res = {}
res["count"] = q({"aggregate_by": {"n": ["Count"]}})["aggregations"]
res["asc"] = [r["id"] for r in q({"rank_by": ["id", "asc"], "top_k": 1200})["rows"]]
res["range"] = [r["id"] for r in q({"filters": ["And", [["id", "Gte", 500000], ["id", "Lt", 500300]]], "rank_by": ["id", "asc"], "top_k": 400})["rows"]]
res["in"] = sorted(r["id"] for r in q({"filters": ["id", "In", list(range(1, 2_600_000, 99991))], "rank_by": ["id", "asc"], "top_k": 100})["rows"])
res["ann"] = {}
for i in range(0, 40, 4):
    res["ann"][i] = [r["id"] for r in q({"rank_by": ["vector", "ANN", vec(i)], "top_k": 10})["rows"]]
json.dump(res, open(out, "w"))
