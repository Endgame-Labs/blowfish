"""Shared paths, dataset loading, endpoints, and scoring for the JR harness."""

from __future__ import annotations

import json
import os
import random
import subprocess
import time
from pathlib import Path

import httpx

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
WORK = Path(os.environ.get("JR_WORK", REPO / ".scratch" / "jr2"))

# Public vendor hosts by default. Keys come from the environment only.
EMBED_URL = os.environ.get("JR_EMBED_URL", "https://api.fireworks.ai/inference/v1")
EMBED_KEY = os.environ.get("FIREWORKS_API_KEY")
EMBED_MODEL = os.environ.get("JR_EMBED_MODEL", "accounts/fireworks/models/qwen3-embedding-8b")
EMBED_DIMS = 1024
EMBED_USD_PER_MTOK = 0.10  # Fireworks list price for 8B embedding models; check before relying on it
QUERY_INSTRUCT = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery: "
TPUF_URL = os.environ.get("JR_TPUF_URL", "https://gcp-us-central1.turbopuffer.com")
TPUF_KEY = os.environ.get("TURBOPUFFER_API_KEY")
JEV_UPSTREAM = os.environ.get("JR_JEV_UPSTREAM", "https://api.typesafe.ai")
JEV_KEY = os.environ.get("TYPESAFE_API_KEY")
JEV_USD_PER_MTOK = float(os.environ.get("JR_JEV_USD_PER_MTOK", "0.10"))  # assumed until TypeSafe prices it
BF_URL = os.environ.get("JR_BF_URL", "http://127.0.0.1:18080")

# Dev split (for tuning) and test split (official) per dataset.
SPLITS = {
    "scifact": {"dev": "train", "test": "test"},
    "nfcorpus": {"dev": "dev", "test": "test"},
    "fiqa": {"dev": "dev", "test": "test"},
    # No dev split: tune nothing here; the opponent and first-stage mode come from the datasets that have one.
    "arguana": {"dev": None, "test": "test"},
    "scidocs": {"dev": None, "test": "test"},
    "trec-covid": {"dev": None, "test": "test"},
    "webis-touche2020": {"dev": None, "test": "test"},
    "quora": {"dev": "dev", "test": "test"},
    # JR4: corpora over 1M docs, BM25 first stage only. A dataset with no dev split takes the default opponent.
    "dbpedia-entity": {"dev": "dev", "test": "test"},
    "nq": {"dev": None, "test": "test"},
    "hotpotqa": {"dev": "dev", "test": "test"},
    "fever": {"dev": "dev", "test": "test"},
    "climate-fever": {"dev": None, "test": "test"},
    # MS MARCO: the official dev queries are the benchmark ("test"); a seeded sample of train is its dev. DL19 and DL20 are
    # their own datasets over the same corpus (their directories link to msmarco's corpus), with no dev split.
    "msmarco": {"dev": "train", "test": "dev"},
    "msmarco-dl19": {"dev": None, "test": "test"},
    "msmarco-dl20": {"dev": None, "test": "test"},
}
BRIGHT_SUBSETS = ["biology", "earth_science", "economics", "psychology", "robotics", "stackoverflow", "sustainable_living", "leetcode", "pony", "aops", "theoremqa_questions", "theoremqa_theorems"]
SPLITS.update({f"bright-{s}": {"dev": None, "test": "test"} for s in BRIGHT_SUBSETS})
SPLITS.update({f"cqa-{f}": {"dev": None, "test": "test"} for f in ["android", "english", "gaming", "gis", "mathematica", "physics", "programmers", "stats", "tex", "unix", "webmasters", "wordpress"]})
# Datasets that share one blowfish namespace (and corpus file) with another.
NS_OF = {"msmarco-dl19": "msmarco", "msmarco-dl20": "msmarco"}
BEIR_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{}.zip"
# BEIR drops a query's own id from results on these (it is a document in the corpus).
IGNORE_IDENTICAL = {"quora", "arguana"}


def auth(key: str | None) -> dict:
    return {"authorization": f"Bearer {key}"} if key else {}


def doc_text(title: str, text: str) -> str:
    """The one document text every system sees: title, newline, body."""
    title, text = (title or "").strip(), (text or "").strip()
    return f"{title}\n{text}" if title else text


def load_corpus(ds: str) -> dict[str, str]:
    """The corpus, or for a big corpus the saved candidate subset (`cand/<ds>/corpus.sub.jsonl`, written by big.py)."""
    out = {}
    sub = WORK / "cand" / ds / "corpus.sub.jsonl"
    with open(sub if sub.exists() else WORK / "data" / ds / "corpus.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[str(r["_id"])] = doc_text(r.get("title"), r.get("text"))
    return out


def load_queries(ds: str) -> dict[str, str]:
    with open(WORK / "data" / ds / "queries.jsonl") as f:
        return {str(r["_id"]): r["text"] for r in map(json.loads, f)}


def load_qrels(ds: str, split: str) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = {}
    with open(WORK / "data" / ds / "qrels" / f"{split}.tsv") as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            out.setdefault(q, {})[d] = int(s)
    return out


def split_queries(ds: str, which: str, limit: int | None = None, seed: int = 1) -> list[str]:
    """Query ids with at least one relevant doc in the split; dev is subsampled with a fixed seed."""
    if SPLITS[ds][which] is None:
        raise SystemExit(f"{ds} has no {which} split: nothing to tune on, and the test split is not for tuning")
    qrels = load_qrels(ds, SPLITS[ds][which])
    queries = load_queries(ds)
    ids = sorted(q for q, r in qrels.items() if any(s > 0 for s in r.values()) and q in queries)
    if which == "dev" and limit and limit < len(ids):
        ids = sorted(random.Random(seed).sample(ids, limit))
    return ids


def ndcg10(run: dict[str, dict[str, float]], qrels, ds: str, qids: list[str] | None = None) -> dict[str, float]:
    """Per-query nDCG@10 and recall@100 averaged: pytrec_eval, BEIR settings (score 0 is non-relevant)."""
    import pytrec_eval

    # Score every query in qids (default: the run's); one with no results counts as 0.
    qids = list(run) if qids is None else qids
    run = {q: run.get(q, {}) for q in qids}
    qrels = {q: r for q, r in qrels.items() if q in run}
    if ds in IGNORE_IDENTICAL:
        run = {q: {d: s for d, s in r.items() if d != q} for q, r in run.items()}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.100"})
    res = ev.evaluate(run)
    n = max(len(res), 1)
    return {
        "ndcg@10": sum(v["ndcg_cut_10"] for v in res.values()) / n,
        "recall@100": sum(v["recall_100"] for v in res.values()) / n,
        "queries": len(res),
        "per_query": {q: v["ndcg_cut_10"] for q, v in res.items()},
    }


def ranked_run(ids_by_q: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    return {q: {d: float(len(ids) - i) for i, d in enumerate(ids)} for q, ids in ids_by_q.items()}


def pct(xs: list[float], p: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else float("nan")


def git_rev() -> str:
    return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()


def log_config(name: str, config: dict) -> None:
    """Append one line per run: every config, seed, model version, and date."""
    WORK.mkdir(parents=True, exist_ok=True)
    config = {"name": name, "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "git": git_rev(), **config}
    with open(WORK / "configs.jsonl", "a") as f:
        f.write(json.dumps(config) + "\n")


def client(timeout: float = 120) -> httpx.Client:
    return httpx.Client(timeout=timeout)
