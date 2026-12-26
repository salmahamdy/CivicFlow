#!/usr/bin/env python3
"""Service discovery index: data/services.jsonl -> Qdrant collection `gafi_service_catalog`.

    python service_index.py build                      # same storage as index.py: ./qdrant_data or QDRANT_URL
    python service_index.py search "What documents are required to establish an LLC?" [-k 5] [--mode hybrid|dense|sparse]
    python service_index.py status

Embedding, BM25 weighting and connection settings come from index.py. This module only ever writes to
`gafi_service_catalog`; the detailed chunks in `gafi_isc_guide` are never touched.
"""
from __future__ import annotations

import argparse
import sys
import warnings
from enum import Enum
from typing import Protocol, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError
from qdrant_client import QdrantClient, models as m

import index as ix
from service_catalog import Category, ContentType, Law, LegalStructure, ServiceRecord, load_services

COLLECTION = "gafi_service_catalog"
CANDIDATES = 30                 # candidates per retriever before fusion, as in index.search
KEYWORD_FIELDS = ("doc_id", "version", "service_code", "section_no", "category", "legal_structures", "governing_laws",
                  "supported_content_types")
MODEL_FIELD = "embedding_model"


class ServiceIndexError(RuntimeError):
    """The collection is missing or does not match the embedding model in use."""


class TextEmbedder(Protocol):
    def passages(self, texts: list[str]) -> list[list[float]]: ...
    def query(self, text: str) -> list[float]: ...


class Mode(str, Enum):
    HYBRID = "hybrid"
    DENSE = "dense"
    SPARSE = "sparse"


class ServiceFilter(BaseModel):
    """Hard filters. Lists mean "any of these"."""
    model_config = ConfigDict(extra="forbid")
    legal_structure: LegalStructure | None = None
    content_types: list[ContentType] = []
    category: Category | None = None
    governing_law: Law | None = None
    service_codes: list[str] = []


class ServiceCandidate(BaseModel):
    rank: int
    score: float                # RRF, cosine or BM25 depending on mode; orders results, is not a probability
    mode: Mode
    service: ServiceRecord


def to_qdrant_filter(f: ServiceFilter | None) -> m.Filter | None:
    if f is None:
        return None
    must: list[m.Condition] = []

    def match(key: str, values: Sequence[str]) -> None:
        must.append(m.FieldCondition(key=key, match=m.MatchAny(any=list(values))))

    if f.legal_structure:
        match("legal_structures", sorted({f.legal_structure, "any"}))    # "any" = the guide sets no restriction
    if f.content_types:
        match("supported_content_types", f.content_types)
    if f.category:
        match("category", [f.category.value])
    if f.service_codes:
        match("service_code", f.service_codes)
    if f.governing_law:
        # An empty list means the title names no law (I.E, for example), not that the law does not apply.
        must.append(m.Filter(should=[
            m.FieldCondition(key="governing_laws", match=m.MatchAny(any=[f.governing_law])),
            m.IsEmptyCondition(is_empty=m.PayloadField(key="governing_laws"))]))
    return m.Filter(must=must) if must else None


def _dense_size(client: QdrantClient) -> int:
    params = client.get_collection(COLLECTION).config.params
    vectors, sparse = params.vectors, params.sparse_vectors or {}
    if not isinstance(vectors, dict) or "dense" not in vectors or "bm25" not in sparse:
        raise ServiceIndexError(f"{COLLECTION} exists with a different vector layout; rebuild it with: "
                          "python service_index.py build --recreate")
    return vectors["dense"].size


def _create(client: QdrantClient, size: int) -> None:
    client.create_collection(
        COLLECTION,
        vectors_config={"dense": m.VectorParams(size=size, distance=m.Distance.COSINE)},
        sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)})


def build(client: QdrantClient, embedder: TextEmbedder, services: Sequence[ServiceRecord], *,
          model_name: str = ix.MODEL, recreate: bool = False) -> int:
    """Create or refresh the catalog index and return its number of points.

    Everything that can fail without Qdrant (validation, embedding) runs first. Services are then upserted under
    fixed IDs, and only after that are records that left the catalog removed, so the index is never empty mid-way.
    """
    if not services:
        raise ValueError("the service catalog is empty; refusing to rebuild the index")
    ids = [s.service_id for s in services]
    docs = {s.doc_id for s in services}
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate service_id in the catalog")
    texts = [s.embedding_text for s in services]
    vectors = embedder.passages(texts)
    if len(vectors) != len(services) or len({len(v) for v in vectors}) != 1:
        raise ValueError("the embedder did not return one equally sized vector per service")
    avg = sum(len(ix.tokens(t)) for t in texts) / len(texts)      # catalog texts are far shorter than chunks
    points = [m.PointStruct(id=s.service_id, vector={"dense": v, "bm25": ix.sparse(t, avg=avg)},
                            payload={**s.model_dump(mode="json"), MODEL_FIELD: model_name})
              for s, t, v in zip(services, texts, vectors)]

    size = len(vectors[0])
    if client.collection_exists(COLLECTION):
        if recreate:
            client.delete_collection(COLLECTION)
            _create(client, size)
        elif (current := _dense_size(client)) != size:
            raise ServiceIndexError(f"{COLLECTION} holds {current}-dimension vectors but {model_name} produces {size}; "
                              "rebuild it with: python service_index.py build --recreate")
    else:
        _create(client, size)
    with warnings.catch_warnings():                               # on-disk mode has no payload indexes and says so
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        for field in KEYWORD_FIELDS:
            client.create_payload_index(COLLECTION, field, m.PayloadSchemaType.KEYWORD)
    client.upsert(COLLECTION, points, wait=True)
    client.delete(COLLECTION, m.FilterSelector(filter=m.Filter(
        must=[m.FieldCondition(key="doc_id", match=m.MatchAny(any=sorted(docs)))],
        must_not=[m.HasIdCondition(has_id=ids)])), wait=True)
    return client.count(COLLECTION, exact=True).count


def search_services(client: QdrantClient, embedder: TextEmbedder | None, text: str, k: int = 5, *,
                    mode: Mode = Mode.HYBRID, filters: ServiceFilter | None = None,
                    model_name: str = ix.MODEL) -> list[ServiceCandidate]:
    """Top-K candidate services. Dense search always returns its nearest services, even for unrelated questions."""
    if not text.strip():
        raise ValueError("empty query")
    if k < 1:
        raise ValueError("k must be at least 1")
    if mode is not Mode.SPARSE and embedder is None:
        raise ValueError(f"{mode.value} search needs an embedder")
    if not client.collection_exists(COLLECTION):
        raise ServiceIndexError(f"{COLLECTION} does not exist; run: python service_index.py build")
    where = to_qdrant_filter(filters)
    dense = embedder.query(text) if mode is not Mode.SPARSE else None
    if dense is not None and len(dense) != (size := _dense_size(client)):
        raise ServiceIndexError(f"the query vector has {len(dense)} dimensions but {COLLECTION} has {size}")
    bm25 = ix.sparse(text, query=True) if mode is not Mode.DENSE else None
    if bm25 is not None and not bm25.indices:                     # only stop words or punctuation
        bm25 = None
        if mode is Mode.SPARSE:
            return []
    if mode is Mode.HYBRID:
        limit = max(CANDIDATES, k)
        prefetch = [m.Prefetch(query=dense, using="dense", limit=limit, filter=where)]
        if bm25 is not None:
            prefetch.append(m.Prefetch(query=bm25, using="bm25", limit=limit, filter=where))
        hits = client.query_points(COLLECTION, prefetch=prefetch, query=m.FusionQuery(fusion=m.Fusion.RRF),
                                   limit=k, with_payload=True).points
    else:
        hits = client.query_points(COLLECTION, query=dense if mode is Mode.DENSE else bm25, using="dense" if
                                   mode is Mode.DENSE else "bm25", query_filter=where, limit=k, with_payload=True).points
    out: list[ServiceCandidate] = []
    for rank, h in enumerate(hits, 1):
        payload = dict(h.payload or {})
        built_with = payload.pop(MODEL_FIELD, None)
        if dense is not None and built_with != model_name:        # same size, different model: silently wrong results
            raise ServiceIndexError(f"{COLLECTION} was built with {built_with}, not {model_name}; rebuild it first")
        out.append(ServiceCandidate(rank=rank, score=h.score, mode=mode, service=ServiceRecord.model_validate(payload)))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b, q, s = sub.add_parser("build"), sub.add_parser("search"), sub.add_parser("status")
    for p in (b, q, s):
        p.add_argument("--url", help="Qdrant server; default is QDRANT_URL, else ./qdrant_data")
    b.add_argument("--recreate", action="store_true", help=f"drop and recreate {COLLECTION} only (after changing the model)")
    q.add_argument("text")
    q.add_argument("-k", type=int, default=5)
    q.add_argument("--mode", type=Mode, choices=list(Mode), default=Mode.HYBRID, metavar="{hybrid,dense,sparse}")
    q.add_argument("--structure"); q.add_argument("--type", action="append", default=[])
    q.add_argument("--category"); q.add_argument("--law")
    a = ap.parse_args(argv)
    if a.cmd == "search":                                         # reject unknown filter values before loading the model
        try:
            filters = ServiceFilter(legal_structure=a.structure, content_types=a.type, category=a.category, governing_law=a.law)
        except ValidationError as e:
            ap.error("; ".join(f"{x['loc'][0]}: {x['msg']}" for x in e.errors()))
    client = ix.client(a.url)
    try:
        if a.cmd == "build":
            n = build(client, ix.Embedder(), load_services(), recreate=a.recreate)
            print(f"points in {COLLECTION} = {n}")
        elif a.cmd == "status":
            for name in (COLLECTION, ix.COLLECTION):
                n = client.count(name, exact=True).count if client.collection_exists(name) else "missing"
                print(f"{name}: {n}")
        else:
            embedder = None if a.mode is Mode.SPARSE else ix.Embedder()
            for c in search_services(client, embedder, a.text, a.k, mode=a.mode, filters=filters):
                r = c.service
                print(f"{c.rank}. [{c.score:.3f}] {r.service_code}  {r.service_title}\n"
                      f"      {', '.join(r.legal_structures)} | {', '.join(r.supported_content_types)} | p. {', '.join(map(str, r.pages))}")
    except ServiceIndexError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
