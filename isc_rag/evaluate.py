#!/usr/bin/env python3
"""Compare the retrieval methods on data/eval_queries.jsonl, using the indexes you already built.

    python evaluate.py                        # prints the tables, writes data/eval_results.json and data/eval_report.md
    python evaluate.py --llm groq             # also let the router ask an LLM when its rules find no intent
    python evaluate.py --queries my.jsonl     # your own questions, same format ("author" and "split" say whose and which)

How relevance is judged (three separate views, because the first two share metadata with the router's filters):
  service   a chunk is relevant if it applies to an expected service.
  chunk     ... and also has an expected content type (any type if the question names none).
  facts     short passages picked by hand from the guide that a good answer must contain. Independent of metadata.
Baselines receive the original question, as the existing search does. "+ rewritten query" separates the effect of
query rewriting from that of choosing a service. Metrics at 5 use at most five chunks; precision divides by the number returned.
Checklist completeness and facts compare all chunks the router returned with the same number from each baseline.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from qdrant_client import QdrantClient, models as m

import index as ix
import query_understanding as qu
import router as rt
import service_index as si
from service_catalog import ContentType, load_services

DATA = ix.HERE / "data"
K = 5
ROUTER = "hierarchical"


class EvalQuery(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    author: str
    split: Literal["dev", "test"] = "test"       # dev questions were used to improve the rules
    query: str = Field(min_length=1)
    language: Literal["en", "ar", "arz", "mixed"]
    tags: list[str]
    expected: Literal["answer", "clarify", "out_of_scope"]
    services: list[str]
    content_types: list[ContentType]
    facts: list[str]

    @model_validator(mode="after")
    def _consistent(self) -> "EvalQuery":
        if (self.expected == "answer") != bool(self.services):
            raise ValueError(f"{self.id}: services are required exactly when an answer is expected")
        return self

    def is_service(self, p: dict) -> bool:
        return bool(set(self.services) & set(p["applies_to_services"]))

    def is_relevant(self, p: dict) -> bool:
        return self.is_service(p) and (not self.content_types or p["content_type"] in self.content_types)


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_queries(path: Path, chunks: list[dict]) -> list[EvalQuery]:
    queries = [EvalQuery.model_validate(r) for r in load_jsonl(path)]
    if len({q.id for q in queries}) != len(queries):
        raise ValueError("duplicate question id")
    known = {s.service_code for s in load_services()}
    for q in queries:
        if missing := set(q.services) - known:
            raise ValueError(f"{q.id}: unknown services {sorted(missing)}")
        relevant = [c for c in chunks if q.is_relevant(c)]
        for fact in q.facts:
            if not any(fact in c["text"] for c in chunks if q.is_service(c)):
                raise ValueError(f"{q.id}: fact not found in the expected services: {fact}")
        if q.expected == "answer" and not relevant and q.services != ["XI"]:      # XI prints its fee in the overview
            raise ValueError(f"{q.id}: no relevant chunk exists")
    return queries


# ---------------------------------------------------------------- methods
def chunk_filter(types: list[str], structures: list[str]) -> m.Filter | None:
    must = []
    if types:
        must.append(m.FieldCondition(key="content_type", match=m.MatchAny(any=types)))
    if structures:
        must.append(m.FieldCondition(key="legal_structures", match=m.MatchAny(any=[*structures, "any"])))
    return m.Filter(must=must) if must else None


def hybrid(client: QdrantClient, vector: list[float], text: str, k: int, where: m.Filter | None) -> list[dict]:
    """index.search (same candidates, BM25 and RRF), but accepting several content types."""
    prefetch = [m.Prefetch(query=vector, using="dense", limit=max(30, k), filter=where)]
    sparse = ix.sparse(text, True)
    if sparse.indices:
        prefetch.append(m.Prefetch(query=sparse, using="bm25", limit=max(30, k), filter=where))
    return [h.payload for h in client.query_points(ix.COLLECTION, prefetch=prefetch, query=m.FusionQuery(fusion=m.Fusion.RRF),
                                                   limit=k, with_payload=True).points]


Baseline = Callable[[qu.QueryUnderstanding, int], list[dict]]


def baselines(client: QdrantClient, embedder: si.TextEmbedder) -> dict[str, Baseline]:
    """Filters use what query understanding detected, never the expected answer."""
    def run(u: qu.QueryUnderstanding, k: int, types: bool = False, structures: bool = False, rewrite: bool = False) -> list[dict]:
        text = u.normalized_query if rewrite else u.original_query
        where = chunk_filter(u.content_types if types else [], u.legal_structures if structures else [])
        return hybrid(client, embedder.query(text), text, k, where)
    return {
        "unfiltered": lambda u, k: run(u, k),
        "+ rewritten query": lambda u, k: run(u, k, rewrite=True),
        "content type": lambda u, k: run(u, k, types=True),
        "legal structure": lambda u, k: run(u, k, structures=True),
        "content type + structure": lambda u, k: run(u, k, types=True, structures=True),
    }


# ---------------------------------------------------------------- metrics
def metrics(q: EvalQuery, got: list[dict], full: list[dict], relevant: set[str]) -> dict[str, float | None]:
    top = got[:K]
    chunk = [q.is_relevant(p) for p in top]
    text = "\n".join(p["text"] for p in full)
    first = next((i for i, p in enumerate(got, 1) if q.is_relevant(p)), None)
    found = relevant & {p["chunk_id"] for p in full}
    return {
        "service_top1": float(bool(top) and q.is_service(top[0])),
        "service_p5": sum(q.is_service(p) for p in top) / len(top) if top else 0.0,
        "chunk_p5": sum(chunk) / len(top) if top else 0.0,
        "chunk_r5": sum(chunk) / len(relevant) if relevant else None,
        "mrr": 1 / first if first and first <= K else 0.0,
        "hit5": float(any(chunk)),
        "completeness": len(found) / len(relevant) if "checklist" in q.tags and relevant else None,
        "facts": sum(f in text for f in q.facts) / len(q.facts) if q.facts else None,
    }


def mean(values: list[float | None]) -> float | None:
    kept = [v for v in values if v is not None]
    return sum(kept) / len(kept) if kept else None


def percentile(values: list[float], p: float) -> float:
    return sorted(values)[min(len(values) - 1, int(p * len(values)))]


def evaluate(client: QdrantClient, embedder: si.TextEmbedder, queries: list[EvalQuery], chunks: list[dict],
             llm: qu.LLM | None = None) -> dict:
    by_id = {c["chunk_id"]: c for c in chunks}
    router = rt.Router(client, embedder, llm=llm)
    methods = baselines(client, embedder)
    router.retrieve("establish an LLC")                       # load the model before timing anything
    rows: list[dict] = []
    for q in queries:
        relevant = {c["chunk_id"] for c in chunks if q.is_relevant(c)}
        start = time.perf_counter()
        r = router.retrieve(q.query)
        ms = (time.perf_counter() - start) * 1000
        services = [s.service_code for s in r.services]
        returned = [by_id[e.citation.chunk_id] for s in r.services for e in s.evidence]
        outcome = {"needs_clarification": "clarify", "out_of_scope": "out_of_scope"}.get(r.status.value, "answer")
        row = dict(id=q.id, split=q.split, query=q.query, language=q.language, tags=q.tags, expected=q.expected, expected_services=q.services,
                   outcome=outcome, services=services, partial=r.status is rt.Status.PARTIAL,
                   correct=outcome == q.expected and set(services) == set(q.services) and r.status is not rt.Status.PARTIAL,
                   latency_ms={ROUTER: ms}, metrics={})
        if q.expected == "answer":
            row["metrics"][ROUTER] = metrics(q, returned, returned, relevant)
        budget = max(K, len(returned))
        for name, method in methods.items():
            start = time.perf_counter()
            got = method(qu.understand(q.query), K)
            row["latency_ms"][name] = (time.perf_counter() - start) * 1000
            if q.expected == "answer":
                full = got if budget == K else method(qu.understand(q.query), budget)
                row["metrics"][name] = metrics(q, got, full, relevant)
        rows.append(row)
    return dict(settings=dict(k=K, model=ix.MODEL, llm=bool(llm), questions=len(queries), chunks=len(chunks)), rows=rows)


# ---------------------------------------------------------------- report
COLUMNS = [("service_top1", "Right service first"), ("service_p5", "Service P@5"), ("chunk_p5", "Chunk P@5"), ("chunk_r5", "Chunk R@5"),
           ("mrr", "MRR"), ("hit5", "Hit@5"), ("completeness", "Checklist complete"), ("facts", "Facts found")]


def table(header: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, ["---"] + ["---:"] * (len(header) - 1), *rows])


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{v:.0%}"


def report(result: dict, split: str) -> str:
    rows = [r for r in result["rows"] if r["split"] == split]
    if not rows:
        return ""
    answerable = [r for r in rows if r["metrics"]]
    if not answerable:
        return ""
    methods = [n for n in answerable[0]["metrics"] if n != ROUTER] + [ROUTER]
    score = lambda rs, name, key: mean([r["metrics"][name][key] for r in rs])
    about = "not used to improve the rules: this is the honest score" if split == "test" else "used to improve the rules, so expect a flattering score"
    out = [f"# {split.capitalize()} questions ({about})\n\n{len(rows)} questions, {len(answerable)} with an expected answer. Model: {result['settings']['model']}. "
           f"LLM fallback: {'on' if result['settings']['llm'] else 'off'}.\n",
           "## All answerable questions\n", table(["Method", *[t for _, t in COLUMNS]],
           [[n, *[f"{score(answerable, n, c):.2f}" if c == "mrr" else pct(score(answerable, n, c)) for c, _ in COLUMNS]] for n in methods]),
           "\nChunk-level relevance uses the same service and content-type labels as the router's filters, so it favours the router. "
           "\"Facts found\" does not.\n", "## Facts found, by language\n"]
    langs = [l for l in ("en", "ar", "arz", "mixed") if any(r["language"] == l for r in answerable)]
    out.append(table(["Method", *langs], [[n, *[pct(score([r for r in answerable if r["language"] == l], n, "facts")) for l in langs]] for n in methods]))
    out.append("\n## Router decisions\n")
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[{"answer": "one service" if len(r["expected_services"]) == 1 else "several services", "clarify": "should ask back",
                "out_of_scope": "out of scope"}[r["expected"]]].append(r)
    out.append(table(["Question type", "Right", "Asked or declined instead", "Wrong service"], [
        [g, f"{sum(r['correct'] for r in rs)}/{len(rs)}", str(sum(not r["correct"] and r["outcome"] != "answer" for r in rs)),
         str(sum(not r["correct"] and r["outcome"] == "answer" for r in rs))] for g, rs in [*groups.items(), ("all", rows)]]))
    if missed := [r for r in rows if not r["correct"]]:
        out.append("\nMissed:\n" + "\n".join(
            f"- {r['id']} \"{r['query']}\": expected {' + '.join(r['expected_services']) or r['expected']}, got "
            f"{' + '.join(r['services']) or r['outcome']}{' (and asked)' if r['partial'] else ''}" for r in missed))
    out.append("\n## Latency per question (ms)\n")
    out.append(table(["Method", "Median", "95th percentile"], [[n, f"{statistics.median(v):.0f}", f"{percentile(v, .95):.0f}"]
               for n in methods if (v := [r["latency_ms"][n] for r in rows])]))
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--queries", type=Path, default=DATA / "eval_queries.jsonl")
    ap.add_argument("--out", type=Path, default=DATA)
    ap.add_argument("--llm", choices=sorted(qu.PROVIDERS))
    ap.add_argument("--url", help="Qdrant server; default is QDRANT_URL, else ./qdrant_data")
    a = ap.parse_args(argv)
    chunks = load_jsonl(DATA / "chunks.jsonl")
    queries = load_queries(a.queries, chunks)
    client = ix.client(a.url)
    try:
        for name, want in ((ix.COLLECTION, len(chunks)), (si.COLLECTION, len(load_services()))):
            if not client.collection_exists(name) or client.count(name, exact=True).count != want:
                print(f"error: {name} is missing or out of date (expected {want} points); rebuild it first", file=sys.stderr)
                return 1
        result = evaluate(client, ix.Embedder(), queries, chunks, qu.PROVIDERS[a.llm] if a.llm else None)
    finally:
        client.close()
    text = "\n".join(filter(None, (report(result, s) for s in ("test", "dev"))))
    (a.out / "eval_results.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (a.out / "eval_report.md").write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
