"""python test_pipeline.py  - checks chunk facts against the PDF pages and exercises the Qdrant code.
Dense vectors here are random stand-ins, so this tests plumbing and BM25, not the embedding model."""
import json, random
from pathlib import Path
from qdrant_client import QdrantClient
import index as ix
C = [json.loads(l) for l in (Path(__file__).parent / "data/chunks.jsonl").open(encoding="utf-8")]
def text(code, typ): return "\n".join(c["text"] for c in C if code in c["applies_to_services"] and c["content_type"] == typ)

FACTS = [("I.A", "requirements", "EGP 250,000"), ("I.A", "service_time_place", "1 Business Day"), ("I.B", "fees", "Footnotes: (3) the service fee does not apply"),
  ("I.D", "fees", "EGP 9.5"), ("II.A", "service_time_place", "During 24 Hours"), ("III.G", "service_time_place", "Two (2) business days"),
  ("III.F", "service_time_place", "Three (3) business days"), ("IV.A", "service_time_place", "One (1) business day"), ("IV.G", "service_time_place", "Three (3) business days"),
  ("IV.P", "fees", "EGP 4,000"), ("IV.N", "service_time_place", "not stated in the guide"), ("V.A", "fees", "EGP 5,000"), ("V.B", "fees", "Free of charge"),
  ("V.F", "fees", "EGP 15,000"), ("VI.G", "fees", "EGP 2,000 + EGP 5"), ("VII.A", "fees", "EGP 5,005"), ("VIII.A", "fees", "Fawry service at the ISC in Cairo"),
  ("VIII.A", "service_time_place", "Fifteen (15)"), ("VIII.B", "service_time_place", "Ten (10)"), ("VIII.C", "service_time_place", "Seven (7)"), ("X", "fees", "EGP 2,000 per year"), ("0.contacts", "overview", "16035")]
FACTS += [("XI", "service_time_place", "partnerships, and corporations"), ("XI", "service_time_place", "progress status committees.: Service Time: 48 hours")]
for code, typ, want in FACTS:
    assert want in text(code, typ), (code, typ, want, text(code, typ)[:300])
for c in C:
    assert "3 business days from the day" not in c["text"] and "At the same day of receipt" not in c["text"], "outdated text hidden in a picture"
    assert not any(x in c["text"] for x in ("Page |", "....")) and c["pages"] and len(c["embedding_text"]) < 1900
assert len({c["chunk_id"] for c in C}) == len(C)
services = {c["service_code"] for c in C if "." in c["service_code"] and c["service_code"][0] in "IV"}
assert len(services) == 79, len(services)

class Fake:
    def passages(self, t): r = random.Random(0); return [[r.gauss(0, 1) for _ in range(32)] for _ in t]
q = QdrantClient(":memory:")
assert ix.build(q, Fake(), C) == len(C) == ix.build(q, Fake(), C)              # rebuilding does not duplicate
assert ix.build(q, Fake(), C[:-5]) == len(C) - 5                                # stale points are removed
ix.build(q, Fake(), C)
ASK = [("how much is the Bar Association endorsement fee for a joint stock company", {}, "I.B"),
  ("sponsoring a domestic worker required documents", {}, "V.E"), ("mobile food unit licence fee per year", {}, "X"),
  ("register a representative office", {}, "V.P"), ("renew work permit foreign branch manager", {}, "V.O"),
  ("real estate allocation fee", {}, "VII.A"), ("minimum capital single member company", {"structure": "single_member_company"}, "I.E"),
  ("fees for incorporating", {"structure": "limited_liability_company", "content_type": "fees"}, "I.B"),
  ("investment gazette consolidated text", {}, "VI.C"), ("progress status committee fees North Sinai", {}, "VIII.C"),
  ("premier unit fee fast track", {}, "XI"), ("GAFI hotline number", {}, "0.contacts")]
hit = 0
for t, f, want in ASK:
    got = [h.payload["service_code"] for h in ix.search(q, None, t, 5, **f)]
    hit += want in got[:3]; print("ok  " if want in got[:3] else "MISS", want, got, t)
print(f"{len(FACTS)} facts ok, {len(services)} services, {len(C)} chunks, BM25-only top-3: {hit}/{len(ASK)}")
