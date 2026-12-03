# Round W17 identity check: answers (counts, ID order, ranges, ID In, attributes of 26 rows, ANN top 10 of 10 rows) for a 200,000-row load from w16_gen.py. Writes JSON for a byte diff between arms.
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
res["range"] = [r["id"] for r in q({"filters": ["And", [["id", "Gte", 100000], ["id", "Lt", 100300]]], "rank_by": ["id", "asc"], "top_k": 400})["rows"]]
res["in"] = sorted(r["id"] for r in q({"filters": ["id", "In", list(range(1, 200000, 99991))], "rank_by": ["id", "asc"], "top_k": 100})["rows"])
res["ann"] = {}
for i in range(0, 40, 4):
    res["ann"][i] = [r["id"] for r in q({"rank_by": ["vector", "ANN", vec(i)], "top_k": 10})["rows"]]
res["docs"] = {}
ids = list(range(0, 200000, 7919))
r = q({"filters": ["id", "In", ids], "rank_by": ["id", "asc"], "top_k": 100, "include_attributes": True})
for row in r["rows"]:
    res["docs"][row["id"]] = row
res["deleted_schema"] = None
json.dump(res, open(out, "w"))
