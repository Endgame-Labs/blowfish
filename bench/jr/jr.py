"""JR harness CLI: fetch, embed, firststage, serve, rerank-bf, rerank-tpuf, score. See README.md."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
import numpy as np

import common as C

# Jev prompt variants (the yes/no question asked about every candidate). At most four are tried.
VARIANTS = {
    "v1": "Is this document relevant to the query?",
    "v2": "Does this document contain information that answers the query?",
    "v3": "Would a careful reader judge this document a helpful, on-topic result for the query, one that directly addresses what the query asks?",
    "v4": "Does this passage address the specific topic, entities, and information need of the query?",
    # JR2 shorter prompts (tried on dev only).
    "s1": "Does this passage address the query?",
    "s2": "Relevant to the query?",
    "s3": "Is this passage a good answer to the query?",
    "s4": "Does this passage help answer the query?",
    "s5": "Does this passage answer the query, or contain information that is directly useful for answering it?",
}
BF_PORT = 18080


def log(*a):
    print(*a, file=sys.stderr, flush=True)


# ---------------------------------------------------------------- fetch
def cmd_fetch(a):
    for ds in a.datasets:
        out = C.WORK / "data" / ds
        if (out / "corpus.jsonl").exists():
            continue
        out.mkdir(parents=True, exist_ok=True)
        z = out.parent / f"{ds}.zip"
        with httpx.stream("GET", C.BEIR_URL.format(ds), follow_redirects=True, timeout=600) as r:
            r.raise_for_status()
            with open(z, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        with zipfile.ZipFile(z) as zf:
            for m in zf.namelist():
                name = m.split("/", 1)[1] if "/" in m else m
                if not name or m.endswith("/") or ".." in name:
                    continue
                dest = out / name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(m))
        z.unlink()
        log(f"fetched {ds}: {sum(1 for _ in open(out / 'corpus.jsonl'))} docs")


# ---------------------------------------------------------------- embed
def embed_texts(texts: list[str], tag: str) -> tuple[np.ndarray, int]:
    def one(batch):
        for attempt in range(6):
            try:
                r = httpx.post(
                    f"{C.EMBED_URL}/embeddings",
                    headers=C.auth(C.EMBED_KEY),
                    json={"model": C.EMBED_MODEL, "input": batch, "dimensions": C.EMBED_DIMS},
                    timeout=180,
                )
                r.raise_for_status()
                j = r.json()
                v = np.array([d["embedding"] for d in sorted(j["data"], key=lambda d: d["index"])], dtype=np.float32)
                return v, j["usage"]["prompt_tokens"]
            except Exception as e:  # noqa: BLE001
                log(f"embed retry {attempt}: {e}")
                time.sleep(2**attempt)
        raise RuntimeError("embedding failed")

    batches = [texts[i : i + 64] for i in range(0, len(texts), 64)]
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(one, batches))
    v = np.concatenate([r[0] for r in res])[:, : C.EMBED_DIMS]
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    return v, sum(r[1] for r in res)


def cmd_embed(a):
    for ds in a.datasets:
        d = C.WORK / "emb" / ds
        d.mkdir(parents=True, exist_ok=True)
        if not (d / "corpus.npy").exists():
            corpus = C.load_corpus(ds)
            ids = sorted(corpus)
            v, tok = embed_texts([corpus[i] for i in ids], ds)
            np.save(d / "corpus.npy", v)
            (d / "corpus_ids.json").write_text(json.dumps(ids))
            usd = tok / 1e6 * C.EMBED_USD_PER_MTOK
            (d / "corpus_cost.json").write_text(json.dumps({"tokens": tok, "usd": usd}))
            log(f"{ds} corpus: {len(ids)} docs, {tok} tokens, ${usd:.3f}")
        if not (d / "queries.npy").exists():
            queries = C.load_queries(ds)
            ids = sorted(queries)
            v, tok = embed_texts([C.QUERY_INSTRUCT + queries[i] for i in ids], ds)
            np.save(d / "queries.npy", v)
            (d / "queries_ids.json").write_text(json.dumps(ids))
            usd = tok / 1e6 * C.EMBED_USD_PER_MTOK
            (d / "queries_cost.json").write_text(json.dumps({"tokens": tok, "usd": usd}))
            log(f"{ds} queries: {len(ids)}, {tok} tokens, ${usd:.3f}")


# ---------------------------------------------------------------- blowfish server
def bf_models_config(dev_variants=VARIANTS) -> dict:
    cfg = {}
    for name, q in dev_variants.items():
        cfg[f"jev/{name}"] = {
            "provider": "jev",
            "base_url": C.JEV_UPSTREAM,
            "model": "jev-latest",
            "instructions": q,
            "concurrency": 8,
            "timeout_ms": 120000,
            **({"api_key_env": "TYPESAFE_API_KEY"} if C.JEV_KEY else {}),
        }
        for cap in (5, 10, 20):
            cfg[f"jev/{name}-b{cap}"] = {**cfg[f"jev/{name}"], "batch_size": cap}
        for k in (16, 32):  # larger context: more candidates per request
            cfg[f"jev/{name}-c{k}"] = {**cfg[f"jev/{name}"], "max_input_tokens": k * 1024}
    return cfg


def cmd_serve(a):
    run = C.WORK / "server"
    run.mkdir(parents=True, exist_ok=True)
    binary = C.REPO / "target" / "release" / "blowfish"
    env = {"PATH": "/usr/bin:/bin", "BLOWFISH_MODELS_JSON": json.dumps(bf_models_config()), "RUST_LOG": "warn"}
    if C.JEV_KEY:
        env["TYPESAFE_API_KEY"] = C.JEV_KEY
    bf = subprocess.Popen(
        [str(binary), "serve", "--listen", f"127.0.0.1:{BF_PORT}", "--storage-url", f"file://{run}/store"],
        env=env, stdout=open(run / "bf.log", "w"), stderr=subprocess.STDOUT,
    )
    (run / "bf.pid").write_text(str(bf.pid))
    log(f"blowfish pid {bf.pid}; stop with: kill $(cat {run}/bf.pid)")


def bf_post(path, body, timeout=300):
    r = httpx.post(f"{C.BF_URL}{path}", json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()


# ---------------------------------------------------------------- first stage
def cmd_firststage(a):
    ds = a.dataset
    ns = f"jr-{ds}"
    corpus = C.load_corpus(ds)
    emb = C.WORK / "emb" / ds
    # A dataset with no embeddings (Touché: its 164 M-token corpus would pass the embedding cap) is BM25 only.
    dense = (emb / "corpus.npy").exists()
    if dense:
        ids = json.loads((emb / "corpus_ids.json").read_text())
        vec = np.load(emb / "corpus.npy")
        qids_all = json.loads((emb / "queries_ids.json").read_text())
        qvec = dict(zip(qids_all, np.load(emb / "queries.npy")))
    else:
        ids = sorted(corpus)
    queries = C.load_queries(ds)
    try:
        bf_post(f"/v2/namespaces/{ns}/query", {"rank_by": ["id", "asc"], "limit": 1})
        have = True
    except httpx.HTTPStatusError:
        have = False
    if not have:
        for i in range(0, len(ids), 500):
            rows = [{"id": ids[j], "text": corpus[ids[j]], **({"vector": vec[j].tolist()} if dense else {})} for j in range(i, min(i + 500, len(ids)))]
            body = {"upsert_rows": rows}
            if i == 0:
                body["schema"] = {"text": {"type": "string", "full_text_search": True}}
                if dense:
                    body["schema"]["vector"] = {"type": f"[{C.EMBED_DIMS}]f32"}
                    body["distance_metric"] = "cosine_distance"
            bf_post(f"/v2/namespaces/{ns}", body)
        log(f"{ds}: wrote {len(ids)} docs to {ns}")
    for which in a.splits:
        qids = C.split_queries(ds, which, a.limit if which == "dev" else None)
        qrels = C.load_qrels(ds, C.SPLITS[ds][which])
        lists: dict[str, dict[str, list[str]]] = {"dense": {}, "bm25": {}, "hybrid": {}}  # hybrid is RRF, k = 60
        for q in qids:
            d = bf_post(f"/v2/namespaces/{ns}/query", {"rank_by": ["vector", "ANN", qvec[q].tolist()], "top_k": 100}) if dense else {"rows": []}
            b = bf_post(f"/v2/namespaces/{ns}/query", {"rank_by": ["text", "BM25", queries[q]], "top_k": 100})
            dl = [str(r["id"]) for r in d["rows"]]
            bl = [str(r["id"]) for r in b["rows"]]
            score: dict[str, float] = {}
            for lst in (dl, bl):
                for rank, doc in enumerate(lst, 1):
                    score[doc] = score.get(doc, 0) + 1 / (60 + rank)
            lists["dense"][q], lists["bm25"][q] = dl, bl
            lists["hybrid"][q] = sorted(score, key=lambda x: -score[x])[:100]
        out = C.WORK / "cand" / ds
        out.mkdir(parents=True, exist_ok=True)
        summary = {}
        for mode, per in lists.items():
            if not dense and mode != "bm25":
                continue
            m = C.ndcg10(C.ranked_run(per), qrels, ds)
            summary[mode] = {k: round(m[k], 4) for k in ("ndcg@10", "recall@100", "queries")}
            with open(out / f"{which}-{mode}.jsonl", "w") as f:
                for q in qids:
                    f.write(json.dumps({"qid": q, "ids": per[q]}) + "\n")
        log(f"{ds} {which} first stage: {json.dumps(summary)}")
        C.log_config("firststage", {"dataset": ds, "split": which, "queries": len(qids), "embed_model": C.EMBED_MODEL, "dims": C.EMBED_DIMS, "rrf_k": 60, "depth": 100, "result": summary})


def load_cands(ds, which, mode) -> dict[str, list[str]]:
    with open(C.WORK / "cand" / ds / f"{which}-{mode}.jsonl") as f:
        return {r["qid"]: r["ids"] for r in map(json.loads, f)}


# ---------------------------------------------------------------- rerank
def run_queries(fn, qids, concurrency):
    res = {}

    def one(q):
        t = time.perf_counter()
        out = fn(q)
        return q, out, (time.perf_counter() - t) * 1000

    if concurrency == 1:
        for q in qids:
            res[q] = one(q)[1:]
    else:
        with ThreadPoolExecutor(concurrency) as ex:
            for q, out, ms in ex.map(one, qids):
                res[q] = (out, ms)
    return res


def finish(name, ds, which, mode, qids, res, config, extra):
    qrels = C.load_qrels(ds, C.SPLITS[ds][which])
    # Every query counts: one that returned no rows (or no result) scores 0 instead of dropping out.
    run = {q: {d: s for d, s in res.get(q, ([], 0))[0]} for q in qids}
    m = C.ndcg10(C.ranked_run({q: list(r) for q, r in run.items()}), qrels, ds, qids)
    ms = [res[q][1] for q in res]
    out = {
        "name": name, "dataset": ds, "split": which, "first_stage": mode, "queries": len(qids), "empty_results": sum(not r for r in run.values()),
        "ndcg@10": m["ndcg@10"], "p50_ms": C.pct(ms, 50), "p90_ms": C.pct(ms, 90), **extra, "per_query": m["per_query"],
    }
    d = C.WORK / "runs" / ds / which
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{name}.json").write_text(json.dumps(out))
    # JR3: keep the scores too, so fusion with the first stage can be applied offline to any reranker's output.
    (d / f"{name}.scores.json").write_text(json.dumps({q: [[x, s] for x, s in r[0]] for q, r in res.items()}))
    summ = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items() if k != "per_query"}
    log(json.dumps(summ))
    C.log_config(name, {"dataset": ds, "split": which, "first_stage": mode, **config, "result": summ})
    return out


def split_empty(corpus, ids):
    """Candidates with no text cannot be reranked (voyage rejects them: HTTP 502 for the whole request), so
    both sides rerank only the non-empty ones and put the empty ones last, in first-stage order."""
    return [d for d in ids if corpus[d].strip()], [d for d in ids if not corpus[d].strip()]


def with_empty(rows, empty):
    low = min((s for _, s in rows), default=0.0) - 1.0
    return rows + [(d, low - i) for i, d in enumerate(empty)]


def rank_request(ids, model, query):
    return {
        "rank_by": ["id", "asc"],
        "filters": ["id", "In", ids],
        "top_k": len(ids),
        "include_attributes": ["text"],
        "rerank_by": {"model": model, "attribute": "text", "query": query},
    }


def cmd_rerank_bf(a):
    ds, ns = a.dataset, f"jr-{a.dataset}"
    queries = C.load_queries(ds)
    cands = {q: ids[: a.depth] for q, ids in load_cands(ds, a.split, a.first_stage).items()}
    qids = [q for q in C.split_queries(ds, a.split, a.limit, seed=1) if q in cands]
    model = f"jev/{a.variant}"
    corpus = C.load_corpus(ds)
    tokens: list[int] = []

    def fn(q):
        keep, empty = split_empty(corpus, cands[q])
        r = bf_post(f"/v2/namespaces/{ns}/query", rank_request(keep, model, queries[q])) if keep else {"rows": []}
        tokens.append(r.get("performance", {}).get("reranking_tokens", 0))  # blowfish reports rerank tokens itself
        return with_empty([(str(x["id"]), x["$dist"]) for x in r["rows"]], empty)

    res = run_queries(fn, qids, a.concurrency)
    n = max(len(res), 1)
    tot = {"input_tokens": sum(tokens)}
    tot["cost_usd_per_query"] = tot["input_tokens"] / 1e6 * C.JEV_USD_PER_MTOK / n
    tot["tokens_per_query"] = tot["input_tokens"] / n
    tot["tokens_per_pair"] = tot["input_tokens"] / max(n * a.depth, 1)
    finish(f"bf-{a.variant}-{a.first_stage}-d{a.depth}", ds, a.split, a.first_stage, qids, res,
           {"model": model, "instructions": VARIANTS[a.variant.split("-")[0]], "concurrency": a.concurrency, "jev_usd_per_mtok_assumed": C.JEV_USD_PER_MTOK, "limit": a.limit, "depth": a.depth}, tot)


# turbopuffer list prices, US dollars per million input tokens (https://turbopuffer.com/docs/reranking)
TPUF_USD_PER_MTOK = {"cohere/rerank-v3.5": 0.10, "voyage/rerank-3": 0.05, "voyage/rerank-3-lite": 0.02, "zeroentropy/zerank-2": 0.025}


def cmd_rerank_tpuf(a):
    ds, ns = a.dataset, f"blowfish-oracle-jr-{a.dataset}"
    queries = C.load_queries(ds)
    if a.task:  # JR3: the same task description Jev gets, in the same place (the query text)
        queries = {q: f"Instruct: {a.task}\nQuery: {t}" for q, t in queries.items()}
    corpus = C.load_corpus(ds)
    cands = {q: ids[: a.depth] for q, ids in load_cands(ds, a.split, a.first_stage).items()}
    qids = [q for q in C.split_queries(ds, a.split, a.limit, seed=1) if q in cands]
    union = sorted({d for q in qids for d in cands[q]})
    # Ids are short ordinals on turbopuffer (it limits ids to 64 bytes; some BEIR ids pass that); results map back.
    short = {d: f"d{i}" for i, d in enumerate(union)}
    back = {v: k for k, v in short.items()}
    h = {**C.auth(C.TPUF_KEY), "content-type": "application/json"}
    base = f"{C.TPUF_URL}/v2/namespaces/{ns}"
    http = httpx.Client(timeout=300, headers=h)
    try:
        for i in range(0, len(union), 500):
            rows = [{"id": short[d], "text": corpus[d]} for d in union[i : i + 500]]
            body: dict = {"upsert_rows": rows}
            if i == 0:
                body["schema"] = {"text": {"type": "string", "filterable": False}}
            http.post(base, json=body).raise_for_status()
        log(f"uploaded {len(union)} docs to {ns}")
        for model in a.models:
            billing = []
            real_tokens = []  # performance.reranking_tokens: turbopuffer does report rerank tokens

            def fn(q, model=model):
                keep, empty = split_empty(corpus, cands[q])
                for attempt in range(40):
                    r = http.post(f"{base}/query", json=rank_request([short[d] for d in keep], model, queries[q]))
                    if r.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(2**attempt, 30))  # a rate limit from the upstream model provider can last a minute
                        continue
                    r.raise_for_status()
                    break
                if r.status_code != 200:
                    raise RuntimeError(f"query {q}: HTTP {r.status_code} after retries: {r.text[:300]}")
                j = r.json()
                if "rows" not in j:  # never score a query from a response that has no rows: show it
                    raise RuntimeError(f"query {q}: response without rows: {json.dumps(j)[:500]}")
                billing.append(j.get("billing", {}))
                real_tokens.append(j.get("performance", {}).get("reranking_tokens"))
                return with_empty([(back[str(x["id"])], x["$dist"]) for x in j["rows"]], empty)

            res = run_queries(fn, qids, a.concurrency)
            # turbopuffer bills each (query, candidate) pair once; it reports no token count, so use its
            # rule of thumb of 4 bytes per token on the exact pairs sent.
            toks = sum(len(queries[q].encode()) + len(corpus[d].encode()) for q in res for d in cands[q]) / 4
            n = max(len(res), 1)
            have = [t for t in real_tokens if t is not None]
            extra = {"tokens_per_query": sum(have) / len(have) if have else None, "est_tokens_per_query": toks / n, "est_cost_usd_per_query": (sum(have) / len(have) if have else toks / n) / 1e6 * TPUF_USD_PER_MTOK.get(model, 0), "billing_sample": billing[:2], "billing_total": {k: sum(b.get(k, 0) or 0 for b in billing) for k in {k for b in billing for k in b if isinstance(b[k], (int, float))}}}
            finish(f"tpuf-{model.replace('/', '_')}-{a.first_stage}-d{a.depth}{'-inst' if a.task else ''}", ds, a.split, a.first_stage, qids, res,
                   {"model": model, "concurrency": a.concurrency, "limit": a.limit, "depth": a.depth}, extra)
    finally:
        d = http.delete(base)
        if d.status_code >= 400 and d.status_code != 404:
            log(f"WARNING: deleting {ns} returned {d.status_code}: {d.text[:200]}")
        left = httpx.get(f"{C.TPUF_URL}/v1/namespaces", params={"prefix": "blowfish-oracle-jr-"}, headers=C.auth(C.TPUF_KEY)).json()
        log("namespaces left with prefix:", [n["id"] for n in left.get("namespaces", [])])


def cmd_tpuf_tokens(a):
    """turbopuffer's own rerank token counts (performance.reranking_tokens) on a sample of test queries, against
    the 4-bytes-per-token estimate used before. Not scored: the sample only calibrates cost."""
    h = {**C.auth(C.TPUF_KEY), "content-type": "application/json"}
    http = httpx.Client(timeout=300, headers=h)
    out = {}
    for ds in a.datasets:
        ns = f"blowfish-oracle-jr-tok-{ds}"
        base = f"{C.TPUF_URL}/v2/namespaces/{ns}"
        queries, corpus = C.load_queries(ds), C.load_corpus(ds)
        cands = {q: ids[: a.depth] for q, ids in load_cands(ds, "test", a.first_stage).items()}
        qids = [q for q in C.split_queries(ds, "test") if q in cands][: a.n]
        union = sorted({d for q in qids for d in cands[q] if corpus[d].strip()})
        try:
            for i in range(0, len(union), 500):
                body: dict = {"upsert_rows": [{"id": d, "text": corpus[d]} for d in union[i : i + 500]]}
                if i == 0:
                    body["schema"] = {"text": {"type": "string", "filterable": False}}
                http.post(base, json=body).raise_for_status()
            for model in a.models:
                real, est = [], []
                for q in qids:
                    keep, _ = split_empty(corpus, cands[q])
                    j = http.post(f"{base}/query", json=rank_request(keep, model, queries[q])).json()
                    real.append(j["performance"]["reranking_tokens"])
                    est.append(sum(len(queries[q].encode()) + len(corpus[d].encode()) for d in keep) / 4)
                out[f"{ds}/{model}"] = {"queries": len(qids), "real_tokens_per_query": sum(real) / len(real), "est_tokens_per_query": sum(est) / len(est)}
                log(ds, model, json.dumps(out[f"{ds}/{model}"]))
        finally:
            http.delete(base)
    C.log_config("tpuf-tokens", {"depth": a.depth, "result": out})


def cmd_score_first(a):
    """First-stage-only nDCG@10 on a split for a mode (the same candidate order both sides rerank)."""
    ds = a.dataset
    cands = load_cands(ds, a.split, a.first_stage)
    qrels = C.load_qrels(ds, C.SPLITS[ds][a.split])
    m = C.ndcg10(C.ranked_run(cands), qrels, ds)
    print(json.dumps({k: round(v, 4) for k, v in m.items() if k != "per_query"}))


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    for name, fn, args in [
        ("fetch", cmd_fetch, [("datasets", {"nargs": "+"})]),
        ("embed", cmd_embed, [("datasets", {"nargs": "+"})]),
        ("serve", cmd_serve, []),
        ("firststage", cmd_firststage, [("dataset", {}), ("--splits", {"nargs": "+", "default": ["dev"]}), ("--limit", {"type": int, "default": 100})]),
        ("rerank-bf", cmd_rerank_bf, [("dataset", {}), ("--split", {"default": "dev"}), ("--first-stage", {"default": "hybrid"}), ("--variant", {"default": "v1"}), ("--limit", {"type": int, "default": 100}), ("--concurrency", {"type": int, "default": 4}), ("--depth", {"type": int, "default": 100})]),
        ("rerank-tpuf", cmd_rerank_tpuf, [("dataset", {}), ("--split", {"default": "dev"}), ("--first-stage", {"default": "hybrid"}), ("--models", {"nargs": "+"}), ("--limit", {"type": int, "default": 100}), ("--concurrency", {"type": int, "default": 4}), ("--depth", {"type": int, "default": 100}), ("--task", {"default": None})]),
        ("tpuf-tokens", cmd_tpuf_tokens, [("datasets", {"nargs": "+"}), ("--models", {"nargs": "+", "default": ["voyage/rerank-3", "zeroentropy/zerank-2"]}), ("--first-stage", {"default": "dense"}), ("--n", {"type": int, "default": 30}), ("--depth", {"type": int, "default": 50})]),
        ("score-first", cmd_score_first, [("dataset", {}), ("--split", {"default": "test"}), ("--first-stage", {"default": "hybrid"})]),
    ]:
        s = sp.add_parser(name)
        for arg, kw in args:
            s.add_argument(arg, **kw)
        s.set_defaults(fn=fn)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
