"""python -m pytest test_router.py
RUN_MODEL_TESTS=1 repeats the routing questions with the real embedding model.
QDRANT_TEST_URL=http://... uses that server. Both collections there are DELETED first: use an empty one."""
import json
import os
import warnings

import pytest
from qdrant_client import QdrantClient, models as m

import index as ix
import router as rt
import service_index as si
from router import Status
from test_service_index import FAKE, SERVICES, new_client

CHUNKS = [json.loads(line) for line in (ix.HERE / "data/chunks.jsonl").open(encoding="utf-8")]
LLC_DOCS = "What documents are required to establish an LLC?"


def load(client, embedder):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        si.build(client, embedder, SERVICES)
        ix.build(client, embedder, CHUNKS)
    return client


@pytest.fixture(scope="module")
def client():
    c = load(new_client(), FAKE)
    yield c
    c.close()


@pytest.fixture(scope="module")
def router(client):
    return rt.Router(client, FAKE)


def codes(r):
    return [s.service_code for s in r.services]


def ids(service):
    return [e.citation.chunk_id for e in service.evidence]


def expected(code, *types):
    """Chunk ids in guide order, straight from chunks.jsonl."""
    return [c["chunk_id"] for t in types for c in CHUNKS if code in c["applies_to_services"] and c["content_type"] == t]


# question, services in answer ("" = asks back, "-" = out of scope)
ROUTES = [
    (LLC_DOCS, "I.A"), ("ما هي المستندات المطلوبة لتأسيس شركة ذات مسؤولية محدودة؟", "I.A"), ("عايز أفتح شركة ذات مسئولية محدودة محتاج ورق إيه؟", "I.A"),
    ("ايه الورق المطلوب لتأسيس LLC؟", "I.A"), ("List every paper needed to form a joint stock company", "I.A I.B"),
    ("مصاريف تأسيس شركة شخص واحد كام؟", "I.B I.E"), ("رسوم تأسيس شركة تضامن", "I.C"), ("I want to liquidate my LLC", "III.J"),
    ("liquidate a limited partnership", "III.J III.K"), ("تصفية شركة الشخص الواحد", "III.R"), ("عايز أقفل المنشأة الفردية", "III.L"),
    ("إزاي أحول شركتي من مساهمة لذات مسئولية محدودة؟", "III.E"), ("Convert an LLC into a single member company", "III.P"),
    ("تحويل شركة الشخص الواحد إلى شركة مساهمة", "III.O"), ("تحويل شركة من قانون 159 إلى قانون الاستثمار", "III.F"),
    ("Move my company from the free zone framework to internal investment", "III.G"), ("merge my SMC", "III.Q"), ("إجراءات دمج شركتين", "III.H"),
    ("How do I renew a foreigner's work permit under the Investment Law?", "V.J"), ("work permits for foreigners under law 159", "V.K"),
    ("work permit for a foreign branch manager", "V.N"), ("تجديد ترخيص عمل لمدير مكتب تمثيل", "V.T"), ("عايز أجدد الإقامة بتاعتي كمستثمر", "V.D"),
    ("عايز أجيب شغالة من بره مصر", "V.E"), ("residence permit for my maid", "V.F"), ("مد إقامة شغالة", "V.G"), ("entry visa for foreign employees", "V.H"),
    ("اعتماد محضر مجلس الإدارة", "II.B"), ("اعتماد محضر الجمعية العامة غير العادية", "III.A"), ("اعتماد فواتير الاستيراد", "IV.A"),
    ("هو ينفع أعمل فرع لشركتي بره مصر؟", "IV.I"), ("فتح فرع لشركة أجنبية في مصر", "V.M"), ("How do I open a food truck?", "X"),
    ("محتاج قطعة أرض لمصنع", "VII.A"), ("premier unit fee", "XI"), ("establish an LLC and renew my residence permit", "I.A V.D"),
    ("عايز افتح شركة", ""), ("I want to open a restaurant", ""), ("تجديد تصريح عمل لموظف أجنبي", ""), ("ratify general meeting minutes", ""),
    ("What are the fees for an LLC and a sole proprietorship?", ""), ("deregister an LLC", ""), ("fees?", ""), ("ratify minutes", ""),
    ("What is the weather in Cairo?", "-"), ("مين كسب الماتش امبارح؟", "-"), ("ازاي اطلع رخصة قيادة", "-"), ("How do I get a passport?", "-"),
]


@pytest.mark.parametrize("text,want", ROUTES)
def test_routing(router, text, want):
    r = router.retrieve(text)
    assert codes(r) == ([] if want == "-" else want.split())
    assert r.status is (Status.OUT_OF_SCOPE if want == "-" else Status.ANSWERED if want else Status.CLARIFY)
    assert bool(r.clarifications) == (want == "")


def test_routing_table_is_checked_against_the_catalog(client):
    with pytest.raises(rt.RouterError, match="not in the catalog"):
        rt.Router(client, FAKE, services=SERVICES[:-1])


def test_missing_index_is_reported():
    c = QdrantClient(":memory:")
    with pytest.raises(rt.RouterError, match="does not exist"):
        rt.Router(c, FAKE)


# ---------------------------------------------------------------- completeness and order
@pytest.mark.parametrize("service", [s for s in SERVICES if "requirements" in s.supported_content_types], ids=lambda s: s.service_code)
def test_every_checklist_can_be_rebuilt_in_guide_order(router, service):
    payloads = router._sorted(router._scroll([service.service_code], ["requirements"]))
    assert [p["chunk_id"] for p in payloads] == expected(service.service_code, "requirements")
    assert router._complete(payloads)


def test_llc_checklist_is_complete_and_only_about_the_llc_service(router):
    s = router.retrieve(LLC_DOCS).services[0]
    assert s.complete and ids(s) == expected("I.A", "requirements")
    assert [e.part for e in s.evidence] == list(range(1, len(s.evidence) + 1))
    assert "EGP 250,000" in s.evidence[0].text


def test_special_cases_follow_the_main_list(router):
    s = router.retrieve("documents to change my joint stock company into an LLC").services[0]
    flags = [e.special_case for e in s.evidence if e.content_type == "requirements"]
    assert s.service_code == "III.E" and flags == sorted(flags) and True in flags and False in flags


def test_shared_fee_table_reaches_the_llc_service(router):
    s = router.retrieve("How much are the fees to establish an LLC?").services[0]
    assert s.service_code == "I.A" and s.complete and {e.shared_from for e in s.evidence} == {"I.B"}
    assert ids(s) == expected("I.A", "fees") and sorted({p for e in s.evidence for p in e.citation.pages}) == [19, 20]


def test_paired_services_cover_documents_and_fees_without_repeats(router):
    r = router.retrieve("documents and fees to establish a joint stock company")
    found = [i for s in r.services for i in ids(s)]
    assert codes(r) == ["I.A", "I.B"] and len(found) == len(set(found))
    assert set(found) == set(expected("I.A", "requirements", "fees")) and r.services[1].listed_under == ["I.A"]
    assert all(s.no_separate_section == [] for s in r.services)


def test_incomplete_index_is_not_called_complete(client):
    victim = expected("I.C", "requirements")[1]
    point = client.retrieve(ix.COLLECTION, [victim], with_vectors=True)[0]
    client.delete(ix.COLLECTION, m.PointIdsList(points=[victim]), wait=True)
    try:
        s = rt.Router(client, FAKE).retrieve("documents to establish a general partnership").services[0]
        assert s.service_code == "I.C" and not s.complete
    finally:
        client.upsert(ix.COLLECTION, [m.PointStruct(id=point.id, vector=point.vector, payload=point.payload)], wait=True)


def test_general_question_returns_ranked_chunks_of_that_service_only(router):
    s = router.retrieve("I want to liquidate my LLC", k=3).services[0]
    assert len(s.evidence) == 3 and not s.complete and all("III.J" in e.applies_to_services for e in s.evidence)


# ---------------------------------------------------------------- provenance and conditions
def test_citations_match_the_source_chunks(router):
    source = {c["chunk_id"]: c for c in CHUNKS}
    for e in router.retrieve(LLC_DOCS).services[0].evidence:
        c = source[e.citation.chunk_id]
        assert e.text == c["text"] and e.citation.pages == c["pages"] and e.citation.source_url == c["source_url"]


def test_repeated_instructions_cite_the_page_under_this_service(router):
    s = router.retrieve("documents for an investor entry visa").services[0]
    note = next(e for e in s.evidence if e.content_type == "submission_instructions")
    assert s.service_code == "V.B" and note.citation.pages == [134] and note.shared_from == "V.A"


def test_conditions_mark_lines_for_other_structures(router):
    r = router.retrieve(LLC_DOCS)
    lines = {c.text: c.includes_requested for e in r.services[0].evidence for c in e.conditions}
    assert next(v for t, v in lines.items() if "at least 10% of the issued capital" in t) is False
    assert next(v for t, v in lines.items() if t.startswith("▪ In respect of limited liability companies")) is True
    assert next(v for t, v in lines.items() if t.startswith("▪ In respect of public free zone")) is None
    assert any("other legal structures" in n for n in r.notices) and any("Arabic text prevails" in n for n in r.notices)


def test_conditions_cover_lines_under_a_heading():
    text = "13. In respect of share trading:\n  ▪ For joint stock companies:\n  − Submit the EGX notices.\n  ▪ For limited liability companies:\n  − Submit the sale agreement.\n14. A receipt."
    got = [(c.text, c.includes_requested) for c in rt.structure_conditions(text, ["limited_liability_company"])]
    assert ("− Submit the EGX notices.", False) in got and ("− Submit the sale agreement.", True) in got
    assert not any("receipt" in t for t, _ in got)
    assert all(c.includes_requested is None for c in rt.structure_conditions(text, []))


# ---------------------------------------------------------------- clarification and other answers
def test_clarification_uses_the_question_language_and_real_services(router):
    c = router.retrieve("عايز افتح شركة").clarifications[0]
    assert c.reason == "legal_structure" and "نوع الشركة" in c.question
    leads_to = {o.value: o.service_codes for o in c.options}
    assert leads_to["limited_liability_company"] == ["I.A"] and leads_to["single_member_company"] == ["I.B", "I.E"]
    assert "representative_office" not in leads_to and all(o.label and o.label_ar for o in c.options)
    c = router.retrieve("renew a foreigner's work permit").clarifications[0]
    assert c.reason == "governing_law" and {o.value: o.service_codes for o in c.options} == {"law_72_2017": ["V.J"], "law_159_1981": ["V.L"]}


@pytest.mark.parametrize("question,answer", [("I want to start a company", "start {}"), ("I want to liquidate my company", "liquidate {}")])
def test_each_offered_structure_leads_where_it_says(router, question, answer):
    for o in router.retrieve(question).clarifications[0].options:
        assert codes(router.retrieve(answer.format(o.label.split(" (")[0].lower()))) == o.service_codes, o.value


def test_a_loan_exemption_is_answered_or_asked_about(router):
    r = router.retrieve("exempt a loan agreement from stamp duty")      # the real model answers IV.O; keyword search alone may ask
    assert codes(r) == ["IV.O"] or "IV.O" in [o.value for o in r.clarifications[0].options]


def test_partly_clear_question_is_partly_answered(router):
    r = router.retrieve("renew my investor residence and renew a foreigner's work permit")
    assert r.status is Status.PARTIAL and codes(r) == ["V.D"] and r.clarifications[0].reason == "governing_law"


def test_contacts_and_publishing_rules(router):
    r = router.retrieve("GAFI hotline number")
    assert r.status is Status.ANSWERED and not r.services and any("16035" in e.text for e in r.guide_information)
    r = router.retrieve("republish an investment gazette issue")
    assert r.services and any("publishonline.gafi.gov.eg" in e.text for e in r.guide_information)


def test_premier_fee_is_found_in_the_overview(router):
    s = router.retrieve("premier unit fee").services[0]
    assert s.no_separate_section == ["fees"] and any("EGP 10,000" in e.text for e in s.evidence)


def test_disagreeing_searches_ask_instead_of_guessing(client):
    class Contrary(type(FAKE)):
        def query(self, text):
            return super().query("sinai shares trading")
    r = rt.Router(client, Contrary()).retrieve("selling capital assets recommendation")
    assert r.status is not Status.ANSWERED and not r.services


def test_unknown_service_from_the_index_is_rejected(client):
    r = rt.Router(client, FAKE)
    del r.catalog["IV.G"]
    with pytest.raises(rt.RouterError, match="not in the catalog"):
        r.retrieve("selling capital assets recommendation")


def test_text_output_numbers_and_cites(router):
    text = rt.format_result(router.retrieve(LLC_DOCS))
    assert "[1] requirements, p. 13" in text and "complete: yes" in text and "Arabic text prevails" in text
    marked = [line for line in text.splitlines() if "[NOT FOR: Limited liability company (LLC)]" in line]
    assert any("10% of the issued capital" in line for line in marked)
    assert not any(line.strip().startswith("▪ In respect of limited liability companies") for line in marked)


# ---------------------------------------------------------------- real model (opt-in)
@pytest.mark.skipif(os.getenv("RUN_MODEL_TESTS") != "1", reason="set RUN_MODEL_TESTS=1 to run with the embedding model")
def test_routing_with_the_model():
    c, e = QdrantClient(":memory:"), ix.Embedder()
    load(c, e)
    r, right, asked, wrong = rt.Router(c, e), 0, [], []
    for text, want in ROUTES:
        got = r.retrieve(text)
        if codes(got) == ([] if want == "-" else want.split()) and (got.status is Status.OUT_OF_SCOPE) == (want == "-"):
            right += 1
        else:
            (wrong if got.services else asked).append((text, want, codes(got) or got.status.value))
    print(f"\n{right}/{len(ROUTES)} as expected; asked or declined instead: {asked}; wrong: {wrong}")
    assert not wrong


# ---------------------------------------------------------------- replies to the router's own questions
@pytest.mark.parametrize("text", [t for t, want in ROUTES if want == ""] + ["change the legal form of my company", "amend my company"])
def test_every_offered_option_leads_to_an_answer(router, text):
    """Follow each option until there is evidence: no option may loop or lead nowhere."""
    first = router.retrieve(text)
    if not first.clarifications[0].options:
        return
    field = {"legal_structure": "legal_structure", "governing_law": "governing_law"}
    todo = [(first, rt.Answers(), 0)]
    while todo:
        r, answers, depth = todo.pop()
        assert depth < 4, f"{text}: still asking after {depth} answers"
        for c in r.clarifications[:1]:
            for o in c.options:
                new = {field[c.reason]: o.value} if c.reason in field else {"service_codes": [*answers.service_codes, o.value]}
                nxt = answers.model_copy(update=new)
                got = router.retrieve(text, answers=nxt)
                if got.clarifications:
                    todo.append((got, nxt, depth + 1))
                else:
                    assert got.status is Status.ANSWERED and any(s.evidence for s in got.services), (text, o.value)
                    if c.reason in field:
                        assert set(codes(got)) <= set(o.service_codes), (text, o.value)


def test_an_answer_gives_the_same_result_as_the_full_question(router):
    a = router.retrieve("عايز افتح شركة محتاج ورق ايه", answers=rt.Answers(legal_structure="limited_liability_company"))
    b = router.retrieve("عايز افتح شركة ذات مسئولية محدودة محتاج ورق ايه")
    assert codes(a) == codes(b) == ["I.A"] and [ids(s) for s in a.services] == [ids(s) for s in b.services]
    assert any(c.includes_requested is False for s in a.services for e in s.evidence for c in e.conditions)


def test_a_service_that_was_not_offered_is_ignored(router):
    r = router.retrieve(LLC_DOCS, answers=rt.Answers(service_codes=["VII.A"]))
    assert codes(r) == ["I.A"] and r.services[0].selected_by == "rules"
    assert router.retrieve("ratify minutes", answers=rt.Answers(service_codes=["VII.A"])).status is Status.CLARIFY


def test_content_can_be_changed_in_a_follow_up(router):
    r = router.retrieve(LLC_DOCS, answers=rt.Answers(content_types=["fees"]))
    assert codes(r) == ["I.A"] and {e.content_type for e in r.services[0].evidence} == {"fees"}
