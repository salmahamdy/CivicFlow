#!/usr/bin/env python3
"""Stages 6-7: multilingual embeddings + Qdrant index (dense + BM25 hybrid).

    python index.py build  [--url http://localhost:6333]     # default: on-disk index in ./qdrant_data
    python index.py search "ما هي رسوم تأسيس شركة ذات مسئولية محدودة؟" [--type fees] [--structure limited_liability_company]

The model (intfloat/multilingual-e5-large, about 2.2 GB) downloads on first use.
"""
import argparse, json, os, re, zlib
from collections import Counter
from pathlib import Path
from qdrant_client import QdrantClient, models as m

HERE = Path(__file__).parent
COLLECTION = "gafi_isc_guide"
MODEL = os.getenv("EMBED_MODEL", "intfloat/multilingual-e5-large")
KEYWORD = ["doc_id", "version", "authority_abbr", "content_type", "section_no", "service_code", "applies_to_services",
           "legal_structures", "legal_structures_mentioned", "governing_laws", "agencies", "language", "source_sha256"]

class Embedder:
    """E5 models need 'passage: ' / 'query: ' prefixes; without them, ranking quality drops."""
    def __init__(self, name=MODEL):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(name); self.e5 = "e5" in name.lower()
    def passages(self, texts):
        p = "passage: " if self.e5 else ""
        return [v.tolist() for v in self.model.embed([p + t for t in texts], batch_size=16)]
    def query(self, text):
        return next(iter(self.model.embed([("query: " if self.e5 else "") + text]))).tolist()

STOP = set("a an and any are as at be been by for from has have if in into is it its may must not of on or such that the their "
           "this to was what when where which who will with do does how i much my need".split())
def tokens(text):
    out = []
    for w in re.findall(r"\w+", re.sub(r"(?<=\d),(?=\d{3})", "", text.lower())):
        if w not in STOP:
            out.append(re.sub(r"(?<=[a-z]{3})s$", "", re.sub(r"ies$", "y", w)))
    return out
def sparse(text, query=False, avg=110):
    c = Counter(tokens(text)); n = sum(c.values()); acc = {}
    for w, f in c.items():
        i = zlib.crc32(w.encode())
        acc[i] = acc.get(i, 0) + (1.0 if query else f * 2.2 / (f + 1.2 * (.25 + .75 * n / avg)))
    return m.SparseVector(indices=list(acc), values=list(acc.values()))   # IDF is applied by Qdrant

def client(url=None):
    url = url or os.getenv("QDRANT_URL")
    return QdrantClient(url=url, api_key=os.getenv("QDRANT_API_KEY")) if url else QdrantClient(path=str(HERE / "qdrant_data"))

def build(c, embedder, chunks, batch=64):
    vecs = embedder.passages([x["embedding_text"] for x in chunks])
    if not c.collection_exists(COLLECTION):
        c.create_collection(COLLECTION,
            vectors_config={"dense": m.VectorParams(size=len(vecs[0]), distance=m.Distance.COSINE)},
            sparse_vectors_config={"bm25": m.SparseVectorParams(modifier=m.Modifier.IDF)})
        for f in KEYWORD:
            c.create_payload_index(COLLECTION, f, m.PayloadSchemaType.KEYWORD)
        c.create_payload_index(COLLECTION, "pages", m.PayloadSchemaType.INTEGER)
    pts = [m.PointStruct(id=x["chunk_id"], vector={"dense": v, "bm25": sparse(x["embedding_text"])}, payload=x)
           for x, v in zip(chunks, vecs)]
    for i in range(0, len(pts), batch):
        c.upsert(COLLECTION, pts[i:i + batch], wait=True)
    # new points are in place: now drop points of this document that no longer exist
    c.delete(COLLECTION, m.FilterSelector(filter=m.Filter(
        must=[m.FieldCondition(key="doc_id", match=m.MatchValue(value=chunks[0]["doc_id"]))],
        must_not=[m.HasIdCondition(has_id=[p.id for p in pts])])), wait=True)
    return c.count(COLLECTION).count

def make_filter(content_type=None, structure=None, law=None, service=None):
    must = []
    eq = lambda k, *v: must.append(m.FieldCondition(key=k, match=m.MatchAny(any=list(v))))
    if content_type: eq("content_type", content_type)
    if structure: eq("legal_structures", structure, "any")      # "any" = the guide does not restrict the service
    if law: eq("governing_laws", law)
    if service: eq("applies_to_services", service)
    return m.Filter(must=must) if must else None

def search(c, embedder, text, k=5, **flt):
    f = make_filter(**flt); pre = []
    if embedder: pre.append(m.Prefetch(query=embedder.query(text), using="dense", limit=30, filter=f))
    sp = sparse(text, True)
    if sp.indices: pre.append(m.Prefetch(query=sp, using="bm25", limit=30, filter=f))
    return c.query_points(COLLECTION, prefetch=pre, query=m.FusionQuery(fusion=m.Fusion.RRF), limit=k, with_payload=True).points

if __name__ == "__main__":
    a = argparse.ArgumentParser(); s = a.add_subparsers(dest="cmd", required=True)
    b = s.add_parser("build"); q = s.add_parser("search"); q.add_argument("text")
    for x in (b, q): x.add_argument("--url")
    q.add_argument("--type"); q.add_argument("--structure"); q.add_argument("--law"); q.add_argument("--service"); q.add_argument("-k", type=int, default=5)
    a = a.parse_args(); c = client(a.url)
    if a.cmd == "build":
        chunks = [json.loads(l) for l in (HERE / "data/chunks.jsonl").open(encoding="utf-8")]
        print("points in", COLLECTION, "=", build(c, Embedder(), chunks))
    else:
        for h in search(c, Embedder(), a.text, a.k, content_type=a.type, structure=a.structure, law=a.law, service=a.service):
            p = h.payload
            print(f"\n[{h.score:.3f}] {p['breadcrumb']}  (p. {p['page_start']}-{p['page_end']}, {p['service_code']})\n{p['text'][:600]}")
    c.close()
