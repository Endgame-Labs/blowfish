"""JR3: ranking resolution for Jev scores. Direct Jev experiments on dev (cached raw answers), then offline fusion.

The raw answers (every question's answer for every candidate) are cached under `.scratch/jr3/jev/`, so fusion forms and weights are
evaluated offline at no cost. The packing mirrors the blowfish `jev` provider (8,192-token context, 3 bytes per token estimate).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx

import common as C
import jr as J

JEV_URL = C.JEV_UPSTREAM  # the public vendor host unless JR_JEV_UPSTREAM is set; the key is read from the environment only
CTX, CPT = 8192, 3
REQ_TOKENS, KEY_TOKENS = 291, 24
TREC_GRADES = [
    "Irrelevant: the passage has nothing to do with the query.",
    "Related: the passage seems related to the query but does not answer it.",
    "Highly relevant: the passage has some answer for the query, but the answer may be a bit unclear, or hidden amongst extraneous information.",
    "Perfectly relevant: the passage is dedicated to the query and contains the exact answer.",
]
# Question sets. Each entry is a list of (key, spec); a candidate is asked every question in its set.
QSETS = {
    "s1": [("a", {"type": "noul", "instructions": "Does this passage address the query?"})],
    "g4": [("a", {"type": "score", "instructions": "How well does this passage answer the query?", "criteria": TREC_GRADES})],
    "c4": [("a", {"type": "choice", "instructions": "How well does this passage answer the query?",
                  "criteria": {"0": TREC_GRADES[0], "1": TREC_GRADES[1], "2": TREC_GRADES[2], "3": TREC_GRADES[3]}})],
    "m3": [
        ("a", {"type": "noul", "instructions": "Does this passage mention the topic of the query?"}),
        ("b", {"type": "noul", "instructions": "Does this passage partly answer the query?"}),
        ("c", {"type": "noul", "instructions": "Does this passage fully answer the query?"}),
    ],
}
# Other yes/no prompts, tried under fusion (JR2's v4 and s2 to s5 are in jr.VARIANTS; s6 and s7 are new).
for _k, _q in {**{k: v for k, v in J.VARIANTS.items() if k != "s1"},
               "s6": "Does this passage directly answer the query?",
               "s7": "Is this passage relevant to the query?"}.items():
    QSETS[_k] = [("a", {"type": "noul", "instructions": _q})]
LEDGER = C.WORK / "spend.jsonl"


def fs_mode(ds, split) -> str:
    """Dense candidates, or BM25 for a dataset with no embeddings (Touché)."""
    return "dense" if (C.WORK / "cand" / ds / f"{split}-dense.jsonl").exists() else "bm25"


def est(s: str) -> int:
    return math.ceil(len(s.encode()) / CPT)


def qcost(specs) -> int:
    return sum(est(json.dumps(s, ensure_ascii=False)) + KEY_TOKENS for _, s in specs)


def pack(query: str, docs: list[str], specs) -> list[range]:
    fixed = REQ_TOKENS + est(query)
    qc = qcost(specs)
    out, start, used = [], 0, fixed
    for i, d in enumerate(docs):
        c = est(d) + qc
        if i > start and used + c > CTX:
            out.append(range(start, i))
            start, used = i, fixed
        used += c
    out.append(range(start, len(docs)))
    return out


def post(body):
    for attempt in range(8):
        try:
            r = httpx.post(f"{JEV_URL}/v1/systemone", json=body, timeout=180, headers=C.auth(C.JEV_KEY))
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2**attempt, 30))
                continue
            r.raise_for_status()
            return r.json()
        except httpx.TransportError:
            time.sleep(2**attempt)
    raise RuntimeError("jev failed")


def ask(query: str, docs: list[str], qset: str, model="jev-latest"):
    """Raw answers per doc: {key: answer}. Returns (answers, tokens, model_seen)."""
    specs = QSETS[qset]
    budget = CTX * CPT
    query = query[: budget // 4]
    cap = min((CTX - REQ_TOKENS - est(query) - qcost(specs)) * CPT, budget // 4)
    docs = [d[:cap] for d in docs]
    tokens, seen = 0, None
    answers: list[dict] = [{} for _ in docs]
    for r in pack(query, docs, specs):
        state = {"query": query, "documents": {f"d{i}": docs[i] for i in r}}
        qs = {f"d{i}_{k}": {**s, "instructions": f"{s['instructions']} (document d{i})"} for i in r for k, s in specs}
        j = post({"model": model, "state": state, "questions": qs})
        tokens += j["usage"]["input_tokens"]
        seen = j.get("model", seen)
        for i in r:
            answers[i] = {k: j["answers"][f"d{i}_{k}"] for k, _ in specs}
    return answers, tokens, seen


def ledger(**kw):
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(json.dumps({"date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **kw}) + "\n")


def spent_tokens() -> int:
    return sum(json.loads(l).get("tokens", 0) for l in open(LEDGER)) if LEDGER.exists() else 0


def cmd_collect(a):
    """Collect raw Jev answers for a dataset, split, question set, and depth. Cached per (dataset, split, qset, depth, instruction)."""
    ds, split = a.dataset, a.split
    queries = C.load_queries(ds)
    corpus = C.load_corpus(ds)
    cands = {q: ids[: a.depth] for q, ids in J.load_cands(ds, split, fs_mode(ds, split)).items()}
    qids = [q for q in C.split_queries(ds, split, a.limit, seed=1) if q in cands]
    tag = a.tag or "plain"
    out = C.WORK / "jev" / ds / split / f"{a.qset}-d{a.depth}-{tag}.json"
    if out.exists():
        J.log(f"cached {out}")
        return
    prefix = ""
    if a.task:
        prefix = f"Instruct: {a.task}\nQuery: "
    tot = {"tokens": 0}

    def one(q):
        keep, empty = J.split_empty(corpus, cands[q])
        ans, tok, seen = ask(prefix + queries[q], [corpus[d] for d in keep], a.qset) if keep else ([], 0, None)
        tot["tokens"] += tok
        return q, {"ids": keep, "empty": empty, "answers": ans, "tokens": tok, "model": seen}

    t = time.time()
    with ThreadPoolExecutor(a.concurrency) as ex:
        res = dict(ex.map(one, qids))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res))
    models = {r["model"] for r in res.values() if r["model"]}
    ledger(kind="collect", dataset=ds, split=split, qset=a.qset, depth=a.depth, tag=tag, queries=len(qids), tokens=tot["tokens"], models=sorted(models))
    C.log_config(f"jr3-collect-{a.qset}", {"dataset": ds, "split": split, "qset": a.qset, "depth": a.depth, "tag": tag, "task": a.task, "queries": len(qids),
                                           "tokens": tot["tokens"], "models": sorted(models), "secs": round(time.time() - t), "specs": QSETS[a.qset]})
    J.log(f"{ds} {split} {a.qset} d{a.depth} {tag}: {len(qids)} queries, {tot['tokens']} tokens (${tot['tokens']/1e7:.3f}), {sorted(models)}, total so far ${spent_tokens()/1e7:.2f}")


def main():
    p = argparse.ArgumentParser()
    sp = p.add_subparsers(required=True)
    s = sp.add_parser("collect")
    s.add_argument("dataset")
    s.add_argument("--split", default="dev")
    s.add_argument("--qset", required=True)
    s.add_argument("--depth", type=int, default=50)
    s.add_argument("--limit", type=int, default=100)
    s.add_argument("--concurrency", type=int, default=8)
    s.add_argument("--task", default=None)
    s.add_argument("--tag", default=None)
    s.set_defaults(fn=cmd_collect)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
