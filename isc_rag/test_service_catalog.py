"""python -m pytest test_service_catalog.py"""
import hashlib
import json
import re

import pytest
from pydantic import ValidationError

import service_catalog as sc

CHUNKS = sc.load_chunks()
ALIASES = sc.load_aliases()
RECORDS, EXCLUDED = sc.build_catalog(CHUNKS, ALIASES, sc.load_titles_ar())
BY = {r.service_code: r for r in RECORDS}


def chunk(**kw):
    base = dict(chunk_id="x", service_code="I.A", service_title="T", section_no="I", section_title="S", content_type="requirements",
                applies_to_services=["I.A"], legal_structures=["any"], governing_laws=[], pages=[1], doc_id="d", version="1",
                source_url="https://example.org")
    return sc.Chunk(**{**base, **kw})


def test_services_are_separated_from_guide_information():
    assert len(RECORDS) == len(BY) == 82          # 79 lettered services + IX, X, XI
    assert set(EXCLUDED) == {"0", "0.contacts", "0.documents", "VI"}


def test_every_chunk_is_reachable_or_deliberately_excluded():
    for c in CHUNKS:
        for code in c.applies_to_services:
            assert code in EXCLUDED or c.content_type in BY[code].supported_content_types


def test_titles_are_canonical():
    titles = {(c.service_code, c.service_title) for c in CHUNKS}
    assert all((r.service_code, r.service_title) in titles for r in RECORDS)
    assert BY["IX"].service_title.startswith("Licensing through Ministries")


def test_shared_fee_table_is_respected_without_widening_scope():
    for code in ("I.A", "I.E"):
        assert BY[code].shared_content_types["fees"] == ["I.B"]
        assert "fees" in BY[code].supported_content_types and {19, 20} <= set(BY[code].pages)
    assert BY["I.B"].legal_structures == ["joint_stock_company", "single_member_company"]
    assert "limited_liability_company" in BY["I.A"].legal_structures


def test_repeated_instructions_do_not_inflate_pages():
    assert BY["V.A"].pages == [129, 130, 131]
    assert BY["V.B"].pages == [132, 133, 134]
    assert BY["VIII.B"].pages == [204, 205, 206]
    assert "submission_instructions" not in BY["V.C"].supported_content_types   # the guide prints none there


def test_governing_law_requires_more_than_a_passing_mention():
    from pipeline import LAWS, tag
    for r in RECORDS:
        assert r.governing_laws == tag(LAWS, r.service_title), r.service_code
    assert BY["I.E"].governing_laws == [] and BY["I.E"].laws_mentioned == ["law_72_2017"]


@pytest.mark.parametrize("alias,codes", [
    ("establish an LLC", ["I.A"]), ("تأسيس شركة ذات مسئولية محدودة", ["I.A"]), ("تأسيس شركة ذات مسؤولية محدودة", ["I.A"]),
    ("JSC incorporation", ["I.A", "I.B"]), ("تأسيس شركة الشخص الواحد", ["I.B", "I.E"]),
    ("تأسيس منشأة فردية", ["I.D"]), ("تأسيس شركة تضامن", ["I.C"])])
def test_aliases(alias, codes):
    assert [r.service_code for r in RECORDS if alias in r.aliases.en + r.aliases.ar] == codes
    assert all(alias in BY[c].embedding_text for c in codes)


def test_aliases_name_the_act_of_establishing():
    """A bare "LLC" would also pull "liquidate my LLC" toward incorporation."""
    act = ("establish", "formation", "incorporation", "set up", "register", "تأسيس", "إنشاء", "أفتح")
    assert all(any(w in a for w in act) for r in RECORDS if r.section_no == "I" for a in r.aliases.en + r.aliases.ar)


def test_every_service_can_be_found_in_arabic():
    assert all(r.title_ar or r.aliases.ar for r in RECORDS)
    assert {r.service_code for r in RECORDS if not r.title_ar} == {"VI.A", "V.J"}   # no Arabic page; heading conflicts
    assert "تصفية شركة الشخص الواحد" == BY["III.R"].title_ar and BY["III.R"].title_ar_page == 86
    assert all(r.title_ar in r.embedding_text for r in RECORDS if r.title_ar)


def test_arabic_titles_hold_no_page_furniture():
    assert not [r.service_code for r in RECORDS if r.title_ar and re.search("مكان الخدمة|زمن أداء|ملاحظات|«|:$", r.title_ar)]


def test_identifiers_are_stable():
    assert BY["I.A"].service_id == "cbb492ec-de5a-5123-97eb-d35f4aed9e0c"
    assert len({r.service_id for r in RECORDS}) == len(RECORDS)


def test_embedding_text_holds_no_fees():
    assert not any("EGP" in r.embedding_text for r in RECORDS)


def test_generation_is_idempotent_and_leaves_chunks_alone(tmp_path):
    before = hashlib.sha256(sc.CHUNKS.read_bytes()).hexdigest()
    out = tmp_path / "services.jsonl"
    assert sc.main(["--check", "--out", str(out)]) == 1
    assert sc.main(["--out", str(out)]) == 0
    first, stamp = out.read_bytes(), out.stat().st_mtime_ns
    assert sc.main(["--out", str(out)]) == 0
    assert (out.read_bytes(), out.stat().st_mtime_ns) == (first, stamp)
    assert sc.main(["--check", "--out", str(out)]) == 0
    assert sc.load_services(out) == RECORDS
    assert hashlib.sha256(sc.CHUNKS.read_bytes()).hexdigest() == before


def test_committed_catalog_is_current():
    assert sc.main(["--check"]) == 0


@pytest.mark.parametrize("chunks", [
    [chunk(), chunk(service_title="Other")],
    [chunk(applies_to_services=["I.A", "I.Z"]), chunk()],
    [chunk(applies_to_services=["I.B"]), chunk(service_code="I.B", applies_to_services=["I.B"])],
    [chunk(service_code="XII.A", section_no="XII", applies_to_services=["XII.A"])],
])
def test_contradictory_chunks_are_rejected(chunks):
    with pytest.raises(sc.CatalogError):
        sc.build_catalog(chunks, {})


def test_bad_aliases_are_rejected():
    with pytest.raises(sc.CatalogError):
        sc.build_catalog([chunk()], {"I.Z": sc.Aliases(en=["x"])})
    for bad in (dict(en=["LLC", "llc"]), dict(en=["شركة"]), dict(ar=["LLC"]), dict(en=[" LLC"]), dict(fr=["SARL"])):
        with pytest.raises(ValidationError):
            sc.Aliases(**bad)


def test_record_validation():
    good = json.loads(RECORDS[0].model_dump_json())
    for change in (dict(source_url="not a url"), dict(pages=[]), dict(pages=[3, 2]), dict(service_code="II.A"),
                   dict(legal_structures=["any", "sole_proprietorship"]), dict(category="other"), dict(extra=1)):
        with pytest.raises(ValidationError):
            sc.ServiceRecord(**{**good, **change})
