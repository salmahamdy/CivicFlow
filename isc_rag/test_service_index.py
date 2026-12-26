"""python -m pytest test_service_index.py

By default dense vectors are a word-hash stand-in, so these tests cover the Qdrant logic and BM25, not the model.
RUN_MODEL_TESTS=1 also runs the multilingual checks at the end with the real embedding model.
QDRANT_TEST_URL=http://... runs the logic tests on that server. They DELETE both collections there: use an empty one."""
import os
import zlib

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient, models as m

import index as ix
import service_index as si
from service_catalog import load_services
from service_index import Mode, ServiceFilter

SERVICES = load_services()
BY = {s.service_code: s for s in SERVICES}


class FakeEmbedder:
    def __init__(self, size=256):
        self.size = size

    def query(self, text):
        v = [0.0] * self.size
        for w in ix.tokens(text) or ["empty"]:
            v[zlib.crc32(b"d" + w.encode()) % self.size] += 1.0
        return v

    def passages(self, texts):
        return [self.query(t) for t in texts]


FAKE = FakeEmbedder()


def new_client():
    url = os.getenv("QDRANT_TEST_URL")
    c = QdrantClient(url=url) if url else QdrantClient(":memory:")
    for name in (si.COLLECTION, ix.COLLECTION):
        if c.collection_exists(name):
            c.delete_collection(name)
    return c


@pytest.fixture()
def empty():
    c = new_client()
    yield c
    c.close()


@pytest.fixture()
def db(empty):
    assert si.build(empty, FAKE, SERVICES) == len(SERVICES) == 82
    return empty


def codes(hits):
    return [h.service.service_code for h in hits]


def snapshot(c, name):
    points, _ = c.scroll(name, limit=1000, with_payload=True, with_vectors=True)
    return {p.id: (p.payload, p.vector) for p in points}


def test_rebuild_is_idempotent(db):
    before = snapshot(db, si.COLLECTION)
    assert si.build(db, FAKE, SERVICES) == 82
    assert snapshot(db, si.COLLECTION).keys() == before.keys() == {s.service_id for s in SERVICES}


def test_removed_and_changed_services_are_refreshed(db):
    changed = SERVICES[0].model_copy(update={"section_title": "Changed"})
    assert si.build(db, FAKE, [changed, *SERVICES[1:-1]]) == 81
    points = snapshot(db, si.COLLECTION)
    assert SERVICES[-1].service_id not in points
    assert points[changed.service_id][0]["section_title"] == "Changed"


def test_detailed_chunks_are_never_touched(empty):
    empty.create_collection(ix.COLLECTION, vectors_config={"dense": m.VectorParams(size=4, distance=m.Distance.COSINE)})
    empty.upsert(ix.COLLECTION, [m.PointStruct(id=i, vector={"dense": [1, i, 0, 0]}, payload={"doc_id": SERVICES[0].doc_id})
                                 for i in range(1, 6)], wait=True)
    before = snapshot(empty, ix.COLLECTION)
    si.build(empty, FAKE, SERVICES)
    si.build(empty, FAKE, SERVICES[:10])
    si.build(empty, FakeEmbedder(32), SERVICES, recreate=True)
    assert snapshot(empty, ix.COLLECTION) == before


def test_failures_leave_the_index_intact(db):
    before = snapshot(db, si.COLLECTION).keys()

    class Broken(FakeEmbedder):
        def passages(self, texts):
            raise RuntimeError("model failed")

    with pytest.raises(RuntimeError):
        si.build(db, Broken(), SERVICES, recreate=True)
    with pytest.raises(ValueError):
        si.build(db, FAKE, [])
    with pytest.raises(ValueError):
        si.build(db, FAKE, [SERVICES[0], SERVICES[0]])
    with pytest.raises(si.ServiceIndexError, match="--recreate"):
        si.build(db, FakeEmbedder(32), SERVICES)
    assert snapshot(db, si.COLLECTION).keys() == before


def test_model_mismatch_is_reported(db):
    with pytest.raises(si.ServiceIndexError, match="built with"):
        si.search_services(db, FAKE, "LLC", model_name="other-model")
    with pytest.raises(si.ServiceIndexError, match="dimensions"):
        si.search_services(db, FakeEmbedder(32), "LLC")
    assert si.search_services(db, None, "LLC", mode=Mode.SPARSE, model_name="other-model")   # BM25 needs no model


def test_missing_index_and_bad_arguments(empty):
    with pytest.raises(si.ServiceIndexError, match="does not exist"):
        si.search_services(empty, FAKE, "LLC")
    for kw in (dict(text=" "), dict(text="LLC", k=0)):
        with pytest.raises(ValueError):
            si.search_services(empty, FAKE, **kw)
    with pytest.raises(ValueError, match="embedder"):
        si.search_services(empty, None, "LLC")


@pytest.mark.parametrize("mode", list(Mode))
def test_every_mode_returns_ranked_validated_records(db, mode):
    hits = si.search_services(db, FAKE, "establish an LLC", 5, mode=mode)
    assert codes(hits)[0] == "I.A" and hits[0].service == BY["I.A"]
    assert [h.rank for h in hits] == list(range(1, len(hits) + 1)) and len(hits) <= 5
    assert [h.score for h in hits] == sorted((h.score for h in hits), reverse=True)


def test_top_k_can_exceed_the_default_candidate_pool(db):
    assert len(si.search_services(db, FAKE, "company", 60, mode=Mode.HYBRID)) == 60


def test_stop_words_only(db):
    assert si.search_services(db, None, "what is the", mode=Mode.SPARSE) == []
    assert si.search_services(db, FAKE, "what is the", 3)


@pytest.mark.parametrize("mode", list(Mode))
def test_filters(db, mode):
    def found(text="company establishment", **f):
        return [h.service for h in si.search_services(db, FAKE, text, 82, mode=mode, filters=ServiceFilter(**f))]

    llc = found(legal_structure="limited_liability_company")
    assert llc and all({"limited_liability_company", "any"} & set(s.legal_structures) for s in llc)
    inc = found("establish", category="incorporation")
    assert inc and {s.category.value for s in inc} == {"incorporation"}
    assert {s.service_code for s in found("incorporation", service_codes=["I.A", "I.B"])} == {"I.A", "I.B"}
    assert all("conditions" in s.supported_content_types for s in found("mobile catering", content_types=["conditions"]))
    laws = found("incorporation establish", governing_law="law_159_1981", category="incorporation")
    assert {s.service_code for s in laws} == {"I.A", "I.B", "I.E"}      # I.E names no law, so it is kept


def test_shared_fee_table_services_pass_a_fee_filter(db):
    hits = si.search_services(db, FAKE, "establish an LLC", 3, filters=ServiceFilter(content_types=["fees"]))
    assert codes(hits)[0] == "I.A" and hits[0].service.shared_content_types == {"fees": ["I.B"]}


def test_unknown_filter_values_are_rejected():
    for bad in (dict(legal_structure="llc"), dict(content_types=["price"]), dict(category="x"), dict(governing_law="8/1997"), dict(x=1)):
        with pytest.raises(ValidationError):
            ServiceFilter(**bad)


def test_cli_rejects_unknown_filter_before_loading_the_model(capsys):
    with pytest.raises(SystemExit):
        si.main(["search", "x", "--structure", "llc"])
    assert "limited_liability_company" in capsys.readouterr().err


BM25_CASES = [("Establish an LLC", "I.A"), ("تأسيس شركة ذات مسؤولية محدودة", "I.A"), ("عايز أفتح منشأة فردية", "I.D"),
              ("merger through absorption", "III.H"), ("sponsoring a domestic worker", "V.E"), ("mobile catering licence", "X"),
              ("register a representative office", "V.P")]


@pytest.mark.parametrize("text,want", BM25_CASES)
def test_bm25_alone_finds_named_services(db, text, want):
    assert want in codes(si.search_services(db, None, text, 3, mode=Mode.SPARSE))


# ---------------------------------------------------------------- real model (opt-in)
MODEL_CASES = [
    ("What documents are required to establish an LLC?", "I.A"),
    ("ما هي المستندات المطلوبة لتأسيس شركة ذات مسؤولية محدودة؟", "I.A"),
    ("ما هي المستندات المطلوبة لتأسيس شركة ذات مسئولية محدودة؟", "I.A"),
    ("عايز أفتح شركة ذات مسئولية محدودة محتاج ورق إيه؟", "I.A"),
    ("ايه الورق المطلوب لتأسيس LLC؟", "I.A"),
    ("How much does it cost to register a sole proprietorship?", "I.D"),
    ("رسوم تأسيس شركة تضامن", "I.C"),
    ("How do I renew a foreigner's work permit under the Investment Law?", "V.J"),
    ("تصفية شركة الشخص الواحد", "III.R"),
    ("ترخيص عربية أكل متنقلة", "X"),
    ("تسجيل مكتب تمثيل لشركة أجنبية", "V.P"),
    ("تخصيص أرض لمشروع استثماري", "VII.A"),
    # added with the Arabic titles; worded differently from the titles and aliases
    ("I want to liquidate my LLC", "III.J"),
    ("How do I close down my representative office?", "V.R"),
    ("عايز أقفل شركة الشخص الواحد بتاعتي", "III.R"),
    ("إجراءات دمج شركتين", "III.H"),
    ("عايز أجدد الإقامة بتاعتي كمستثمر", "V.D"),
    ("تجديد تصريح عمل لموظف أجنبي", "V.J V.L"),
    ("عايز أجيب شغالة من بره مصر", "V.E"),
    ("إزاي أحول شركتي من مساهمة لذات مسئولية محدودة؟", "III.E"),
    ("فتح فرع لشركة أجنبية في مصر", "V.M"),
    ("عايز أقفل المنشأة الفردية", "III.L"),
]


@pytest.fixture(scope="module")
def real():
    if os.getenv("RUN_MODEL_TESTS") != "1":
        pytest.skip("set RUN_MODEL_TESTS=1 to run with the embedding model")
    c, e = QdrantClient(":memory:"), ix.Embedder()
    si.build(c, e, SERVICES)
    yield c, e
    c.close()


@pytest.mark.parametrize("text,want", MODEL_CASES)
def test_model_finds_service_in_top_3(real, text, want):
    got = codes(si.search_services(*real, text, 5))
    print(f"\n{text}\n  want {want}, got {got}")
    assert set(want.split()) & set(got[:3])
