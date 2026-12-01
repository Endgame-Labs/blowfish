# /// script
# requires-python = ">=3.12"
# dependencies = ["httpx==0.28.1"]
# ///
"""Round BW41: BM25 with one, two, and three numeric boosts on the 1M MS MARCO fixture loaded with `msmarco_load.py --attrs bw41`.

Usage: bw34_shapes.py BASE_URL NAMESPACE OUT_JSON ANSWERS_JSON [--clients 1,16] [--queries 100] [--cold] [--only a,b] [--pid PID] [--log SERVER_LOG]
Each shape draws three disjoint slices of queries (prewarm, one-client, 16-client). Full answers (ids and scores) go to ANSWERS_JSON
for exact comparison across builds (bw32_compare.py); p50 and p90 (ms) go to OUT_JSON. With --cold, every query of the first slice is
preceded by the bench-only `/_bench/drop_caches`, so each runs on empty engine caches.
"""
import argparse, asyncio, json, os, re, time
from pathlib import Path
import httpx

UINTS = ("pr", "m1", "m50", "m90")  # uint attributes may stand alone; a float needs Max
QUERIES = Path(__file__).parent / "data" / "bm25-msmarco.json"


def words(text):
    return [w for w in re.findall(r"[a-z]+", text.lower()) if len(w) > 2]


def unique_triples(queries):
    seen, uniq = set(), []
    for q in queries:
        for w in words(q["request"]["rank_by"][2]):
            if w not in seen:
                seen.add(w)
                uniq.append(w)
    return [uniq[i:i + 3] for i in range(0, len(uniq) - 2, 3)]


def build(queries, n):
    """shape name -> list of 3 slices of n request bodies."""
    texts = [q["request"]["rank_by"][2].strip() for q in queries]
    base = {"top_k": 10, "include_attributes": ["id"], "consistency": {"level": "strong"}}

    def slices(make):
        usable = [make(t) for t in texts]
        return [usable[i * n:(i + 1) * n] for i in range(3)]

    def A(a):
        return ["Attribute", a]

    def W(w, a):
        return ["Product", w, ["Attribute", a]]

    def shape(f):
        return slices(lambda t: dict(base, rank_by=f(["text", "BM25", t])))

    out = {
        # controls: one boost
        "one_pr": shape(lambda b: ["Sum", [b, A("pr")]]),
        "one_w": shape(lambda b: ["Sum", [b, W(0.5, "pr")]]),
        # two boosts, independent
        "nest_inner": shape(lambda b: ["Sum", [b, ["Sum", [A("pr"), A("pr2")]]]]),
        "nest_outer": shape(lambda b: ["Sum", [["Sum", [b, A("pr")]], A("pr2")]]),
        "flat3": shape(lambda b: ["Sum", [b, A("pr"), A("pr2")]]),
        "flat3_w": shape(lambda b: ["Sum", [b, W(0.5, "pr"), W(2, "pr2")]]),
        # two boosts, negatively correlated (prn = 100 - pr)
        "neg_inner": shape(lambda b: ["Sum", [b, ["Sum", [A("pr"), A("prn")]]]]),
        "neg_outer": shape(lambda b: ["Sum", [["Sum", [b, A("pr")]], A("prn")]]),
        "neg_flat3": shape(lambda b: ["Sum", [b, A("pr"), A("prn")]]),
        "neg_w": shape(lambda b: ["Sum", [b, W(1, "pr"), W(0.5, "prn")]]),
        # one boost nested in Max and Product
        "max_boost": shape(lambda b: ["Max", [b, W(0.5, "pr")]]),
        "max_sum": shape(lambda b: ["Max", [["Sum", [b, A("pr")]], W(0.5, "pr2")]]),
        "prod_sum": shape(lambda b: ["Product", 2, ["Sum", [b, A("pr")]]]),
        "prod_two": shape(lambda b: ["Product", 2, ["Sum", [b, A("pr"), A("pr2")]]]),
        # controls the round must not slow (BW28 and earlier shapes)
        "plain": shape(lambda b: b),
        "dominating": shape(lambda b: ["Sum", [b, ["Product", 200, ["Saturate", ["Attribute", "pop"], {"midpoint": 300}]]]]),
        "popularity": shape(lambda b: ["Sum", [b, ["Product", 3, ["Saturate", ["Attribute", "pop"], {"midpoint": 100}]]]]),
        "recency": shape(lambda b: ["Sum", [b, ["Product", 2, ["Decay", ["Dist", ["Attribute", "ts"], 1_700_000_000], {"midpoint": 20_000_000}]]]]),
        "two_clauses": shape(lambda b: ["Sum", [["Saturate", b, {"midpoint": 8}], ["Saturate", b, {"midpoint": 3}]]]),
        "dist": shape(lambda b: ["Dist", b, 10]),
        # two bounded boosts: nested (one term before this round) and flat (two terms)
        "sat_nested": shape(lambda b: ["Sum", [b, ["Sum", [["Product", 3, ["Saturate", ["Attribute", "pop"], {"midpoint": 100}]],
                                                          ["Product", 2, ["Saturate", ["Attribute", "pr"], {"midpoint": 50}]]]]]]),
        "sat_flat": shape(lambda b: ["Sum", [b, ["Product", 3, ["Saturate", ["Attribute", "pop"], {"midpoint": 100}]],
                                             ["Product", 2, ["Saturate", ["Attribute", "pr"], {"midpoint": 50}]]]]),
        "max_inner": shape(lambda b: ["Sum", [b, ["Max", [A("pr"), A("pr2")]]]]),
    }
    return out


def outcomes(path, offset):
    """Counts of `sum outcome` stage lines the server logged after byte `offset`."""
    if not path:
        return {}, 0
    data = Path(path).read_bytes()
    c = {}
    for m in re.finditer(rb"STAGE sum outcome (\w+)", data[offset:]):
        c[m.group(1).decode()] = c.get(m.group(1).decode(), 0) + 1
    return c, len(data)


def rows_of(result):
    return [[row["id"], row.get("$dist")] for row in result["rows"]]


async def run(client, url, reqs, clients):
    lats, answers = [], {}
    idx = iter(range(len(reqs)))

    async def worker():
        for i in idx:
            t = time.perf_counter()
            r = await client.post(url, json=reqs[i])
            dt = (time.perf_counter() - t) * 1000
            assert r.status_code == 200, r.text[:300]
            lats.append(dt)
            j = r.json()
            answers[i] = [rows_of(x) for x in j["results"]] if "results" in j else rows_of(j)

    t = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(clients)])
    return lats, answers, time.perf_counter() - t


def cpu_seconds(pid):
    """User plus system CPU seconds of a process (all threads), or 0 without a pid."""
    if not pid:
        return 0.0
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def pct(v, q):
    v = sorted(v)
    return v[min(len(v) - 1, int(q * len(v)))]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("namespace"); ap.add_argument("out"); ap.add_argument("answers")
    ap.add_argument("--clients", default="1,16"); ap.add_argument("--queries", type=int, default=100)
    ap.add_argument("--cold", action="store_true"); ap.add_argument("--only", default="")
    ap.add_argument("--pid", type=int, default=0, help="server PID: also report server CPU ms per query")
    ap.add_argument("--log", default="", help="server log (BF_TRACE_STAGES=1): count list outcomes per shape")
    a = ap.parse_args()
    sh = build(json.loads(QUERIES.read_text()), a.queries)
    if a.only:
        sh = {k: v for k, v in sh.items() if k in a.only.split(",")}
    url = f"{a.base}/v2/namespaces/{a.namespace}/query"
    result, answers = {}, {}
    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64), timeout=600) as client:
        for name, sl in sh.items():
            answers[name] = {}
            if a.cold:
                cpu = cpu_seconds(a.pid)
                lats, ans = [], {}
                for i, body in enumerate(sl[0]):
                    await client.post(f"{a.base}/_bench/drop_caches")
                    l, an, _ = await run(client, url, [body], 1)
                    lats += l; ans[i] = an[0]
                cpu = cpu_seconds(a.pid) - cpu
                result[name] = {"first_ms": lats[0], "p50": pct(lats, .5), "p90": pct(lats, .9),
                                "cpu_ms": 1000 * cpu / len(lats)}
                answers[name]["cold"] = ans
            else:
                await run(client, url, sl[0], 1)
                result[name] = {}
                for n, c in enumerate(map(int, a.clients.split(","))):
                    cpu = cpu_seconds(a.pid)
                    _, off = outcomes(a.log, 0)
                    lats, ans, wall = await run(client, url, sl[n + 1], c)
                    oc, _ = outcomes(a.log, off)
                    result[name][f"c{c}_outcomes"] = oc
                    cpu = cpu_seconds(a.pid) - cpu
                    result[name][f"c{c}"] = {"p50": pct(lats, .5), "p90": pct(lats, .9), "qps": len(lats) / wall,
                                             "cpu_ms": 1000 * cpu / len(lats)}
                    result[name]["nonempty"] = result[name].get("nonempty", 0) + sum(1 for v in ans.values() if v)
                    answers[name][f"c{c}"] = ans
            print(name, json.dumps(result[name]), flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1))
    Path(a.answers).write_text(json.dumps(answers))

asyncio.run(main())
