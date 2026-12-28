"""python -m pytest test_guide_agent.py      (from the backend folder; needs no model, no Ollama and no API key)"""
import json
import re
import sys
from pathlib import Path

import pytest

sys.path[:0] = [str(Path(__file__).parent), str(Path(__file__).parent.parent / "isc_rag")]

import guide_agent as ga                                                       # noqa: E402
import query_understanding as qu                                               # noqa: E402
import router as rt                                                            # noqa: E402
from test_router import LLC_DOCS, load                                         # noqa: E402
from test_service_index import FAKE, new_client                                # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def router():
    client = load(new_client(), FAKE)
    ga._router = rt.Router(client, FAKE)
    yield
    ga._router = None
    client.close()


@pytest.fixture
def chat(request):
    return lambda message="", choice=None: ga.ask(request.node.nodeid, message, choice)


def codes(reply):
    return [s["code"] for s in reply["services"]]


def kinds(reply):
    return {x["content_type"] for s in reply["services"] for x in s["sections"]}


def test_a_complete_question_is_answered_with_pages(chat):
    r = chat(LLC_DOCS)
    assert r["status"] == "answered" and codes(r) == ["I.A"] and r["services"][0]["complete"] and r["about"] is None
    sections = r["services"][0]["sections"]
    assert [s["n"] for s in sections] == list(range(1, len(sections) + 1)) and all(s["pages"] for s in sections)
    assert r["source"]["version_date"] == "2026-10-19"


def test_no_line_of_the_guide_is_lost(chat):
    r = chat(LLC_DOCS)
    shown = [x["text"] for s in r["services"][0]["sections"] for x in s["lines"]]
    want = [line.strip() for e in ga._router.retrieve(LLC_DOCS).services[0].evidence for line in e.text.split("\n") if line.strip()]
    assert shown == want


@pytest.mark.parametrize("reply", ["LLC", "ذات مسئولية محدودة", "شركة ذات مسؤولية محدودة", "1", "١", "عايز أفتح شركة ذات مسئولية محدودة"])
def test_a_typed_reply_completes_the_first_question(chat, reply):
    asked = chat("عايز أفتح شركة، محتاج ورق إيه؟")
    assert asked["status"] == "needs_clarification" and len(asked["clarification"]["options"]) == 7
    r = chat(reply)
    assert r["status"] == "answered" and codes(r) == ["I.A"] and r["arabic"]
    assert "requirements" in kinds(r) and "fees" not in kinds(r)          # still about the documents
    assert r["about"] == "عايز أفتح شركة، محتاج ورق إيه؟"


def test_a_clicked_option_completes_the_first_question(chat):
    asked = chat("I want to open a company")
    r = chat(choice=asked["clarification"]["options"][0]["value"])
    assert r["status"] == "answered" and codes(r) == ["I.A"]


@pytest.mark.parametrize("reply,code", [("72", "V.J"), ("قانون 159", "V.L"), ("Investment Law", "V.J"), ("2", "V.L")])
def test_the_law_can_be_answered_in_words_or_numbers(chat, reply, code):
    assert chat("تجديد تصريح عمل لموظف أجنبي")["status"] == "needs_clarification"
    assert codes(chat(reply)) == [code]


@pytest.mark.parametrize("text,want", [("and the fees?", "fees"), ("والرسوم كام؟", "fees"), ("what are the steps?", "procedure"),
                                       ("how long does it take?", "service_time_place"), ("طيب والمدة؟", "service_time_place"),
                                       ("طب والمصاريف؟", "fees"), ("هياخد وقت قد ايه؟", "service_time_place"), ("وبالنسبة للخطوات؟", "procedure")])
def test_a_follow_up_keeps_the_subject(chat, text, want):
    chat(LLC_DOCS)
    r = chat(text)
    assert codes(r) == ["I.A"] and want in kinds(r) and r["about"] == LLC_DOCS and "requirements" not in kinds(r)


def test_a_follow_up_can_change_the_company_type(chat):
    chat("رسوم تأسيس شركة تضامن")
    r = chat("طيب والشركة المساهمة؟")
    assert set(codes(r)) == {"I.A", "I.B"} and "fees" in kinds(r)


def test_a_number_keeps_the_language(chat):
    assert not chat("renew a work permit for a foreign employee")["arabic"]
    r = chat("159")
    assert codes(r) == ["V.L"] and not r["arabic"]


@pytest.mark.parametrize("text", ["يعني ايه تضامن؟", "ايه الفرق بين المساهمة والتضامن؟", "what is an LLC?"])
def test_asking_about_an_option_does_not_choose_it(chat, text):
    chat("عايز أفتح شركة")
    r = chat(text)
    assert r["status"] == "needs_clarification" and not r["services"] and len(r["clarification"]["options"]) == 7
    assert codes(chat("شركة تضامن")) == ["I.C"]


def test_courtesy_does_not_disturb_the_conversation(chat):
    assert chat("hello")["status"] == "aside"
    chat(LLC_DOCS)
    assert chat("شكرا!")["status"] == "aside" and chat("ok thank you")["status"] == "aside"
    assert codes(chat("and the fees?")) == ["I.A"]


def test_a_new_question_replaces_the_old_one(chat):
    chat(LLC_DOCS)
    assert codes(chat("I want to liquidate my LLC")) == ["III.J"]
    chat("عايز أفتح شركة")                                                 # leaves a question open
    r = chat("محتاج قطعة أرض لمصنع")
    assert codes(r) == ["VII.A"] and r["clarification"] is None


def test_new_subjects_are_not_mistaken_for_follow_ups(chat):
    chat(LLC_DOCS)
    r = chat("fees for a driving licence")
    assert "I.A" not in codes(r)


def test_off_topic_messages_keep_the_conversation(chat):
    chat(LLC_DOCS)
    assert chat("What is the weather in Cairo?")["status"] == "out_of_scope"
    assert codes(chat("and the fees?")) == ["I.A"]
    chat("عايز أفتح شركة")
    again = chat("الجو عامل إيه النهارده؟")
    assert again["status"] == "needs_clarification" and again["clarification"]["options"]
    assert codes(chat("LLC")) == ["I.A"]


def test_options_expire(chat):
    with pytest.raises(ga.ExpiredChat):
        chat(choice="limited_liability_company")
    chat("عايز أفتح شركة")
    with pytest.raises(ga.ExpiredChat):
        chat(choice="VII.A")


def test_sessions_are_separate():
    ga.ask("one", "عايز أفتح شركة")
    assert not codes(ga.ask("two", "LLC"))
    assert codes(ga.ask("one", "LLC")) == ["I.A"]


def test_lines_for_other_company_types_are_marked_and_kept_from_the_model(chat):
    r = chat(LLC_DOCS)
    lines = [x for s in r["services"][0]["sections"] for x in s["lines"]]
    marked = [x for x in lines if x["not_for"]]
    assert marked and all("LLC" in x["not_for"] for x in marked)
    readable = "\n".join(line for s in r["services"][0]["sections"] for line in ga._evidence_lines(s))
    assert not any(x["text"] in readable for x in marked)


def test_every_notice_has_an_arabic_version(chat):
    for q in (LLC_DOCS, "ما هي المستندات المطلوبة لتأسيس شركة ذات مسؤولية محدودة؟", "إجراءات دمج شركتين"):
        assert set(ga._router.retrieve(q).notices) <= set(ga.NOTICES_AR)


# ---------------------------------------------------------------- summary
def fake_llm(monkeypatch, *points, seen=None):
    """`source` is found by a phrase of the item, as numbered in the prompt."""
    def llm(system, question, schema):
        if seen is not None:
            seen.append((system, question))
        items = dict(re.findall(r"\n\[(\d+)\]\n([^\0]*?)(?=\n\n\[|\Z)", question))
        find = lambda s: s if isinstance(s, int) else next(int(n) for n, t in items.items() if s in t)
        return json.dumps({"points": [{"text": t, "source": find(s)} for t, s in points]}, ensure_ascii=False)
    monkeypatch.setenv("CIVICFLOW_LLM", "ollama")
    monkeypatch.setitem(qu.PROVIDERS, "ollama", llm)


AUDITOR, BAR_CARD = "Register of Accountants and Auditors", "Bar Association card"


def test_a_condition_cannot_move_to_the_neighbouring_item(chat, monkeypatch, request):
    """Seen with a real model: it tied the EGP 20,000 rule of the lawyer's card (6) to the auditor's certificate (5)."""
    chat("عايز أفتح شركة، محتاج ورق إيه؟")
    r = chat("شركة مساهمة")
    seen = []
    fake_llm(monkeypatch, ("شهادة التسجيل من سجل المحاسبين إذا كان رأس المال 20000 جنيه أو أكثر.", AUDITOR),
             ("صورة كارنيه نقابة المحامين إذا كان رأس المال 20000 جنيه أو أكثر.", BAR_CARD),
             ("صورة كارنيه نقابة المحامين.", BAR_CARD),                    # the condition is missing
             ("شهادة عدم التباس الاسم التجاري.", "non-confusion"), seen=seen)
    points = ga.summarize(request.node.nodeid, r["turn"])["points"]
    assert [p["text"] for p in points] == ["شهادة عدم التباس الاسم التجاري.", "صورة كارنيه نقابة المحامين إذا كان رأس المال 20000 جنيه أو أكثر."]
    assert points[0]["pages"] == [13] and "Arabic" in seen[0][0] and "Wanted: Required documents" in seen[0][1]


def test_missing_items_are_counted(chat, monkeypatch, request):
    r = chat(LLC_DOCS)
    seen = []
    fake_llm(monkeypatch, ("A name certificate.", "non-confusion"), ("The name again.", "non-confusion"), seen=seen)
    s = ga.summarize(request.node.nodeid, r["turn"])
    assert len(s["points"]) == 1 and s["missing"] == 8                     # nine items everybody needs
    assert "exactly 9 points" in seen[0][0] and "Free Zones" not in seen[0][1] and "Bank Attestation" not in seen[0][1]
    f = chat("and the fees?")
    fake_llm(monkeypatch, seen=seen)
    ga.summarize(request.node.nodeid, f["turn"])
    assert "2 to 4 points" in seen[-1][0]


def test_bad_points_are_dropped(chat, monkeypatch, request):
    r = chat(LLC_DOCS)
    fake_llm(monkeypatch, ("Submit 9 copies.", "non-confusion"), ("See the table.", 999), ("شهادة عدم التباس.", "non-confusion"),
             ("A name certificate from the Commercial Register.", "non-confusion"))
    assert [p["text"] for p in ga.summarize(request.node.nodeid, r["turn"])["points"]] == ["A name certificate from the Commercial Register."]


QUESTIONS = (LLC_DOCS, "What are the fees to establish an LLC?", "رسوم تأسيس شركة تضامن", "إجراءات دمج شركتين", "documents to amend an LLC",
             "I want to liquidate my LLC", "تجديد إقامة مستثمر", "محتاج قطعة أرض لمصنع", "How do I open a food truck?")


def test_checklists_show_every_line_once(chat):
    """Regrouping may drop only the repeated "(continued)" headings."""
    for q in QUESTIONS:
        for s in chat(q)["services"]:
            before = [x["text"] for x in (line for part in s["sections"] for line in part["lines"]) if not x["text"].endswith("(continued)")]
            after = [x["text"] for b in s["checklists"] for i in b["items"] for x in i["lines"]]
            assert sorted(before) == sorted(after), q
            assert all(len(re.findall(r"^\d+[.)]", "\n".join(x["text"] for x in i["lines"]), re.M)) <= 1 for b in s["checklists"] for i in b["items"])


def test_the_checklist_separates_situations_from_what_everybody_needs(chat):
    [block] = [b for b in chat(LLC_DOCS)["services"][0]["checklists"] if b["content_type"] == "requirements"]
    number = lambda need: [int(re.match(r"\d+", i["lines"][0]["text"])[0]) for i in block["items"] if i["need"] == need]
    assert number("always") == [1, 3, 4, 5, 6, 7, 8, 9, 10] and number("situation") == [11, 12, 13, 14] and number("other_type") == [2]


def _by_need(service):
    [block] = [b for b in service["checklists"] if b["content_type"] == "requirements"]
    return {need: [i["lines"][0]["text"] for i in block["items"] if i["need"] == need] for need in ("always", "situation", "other_type")}


def test_liquidation_lists_are_not_mixed(chat):
    """The guide prints one list for partnerships and one for corporations under the same title."""
    llc = _by_need(chat("documents to liquidate my LLC")["services"][0])
    assert [t[:2] for t in llc["always"]] == ["Fo", "1.", "2.", "3.", "4."] and "extraordinary general meeting" in llc["always"][1]
    assert len(llc["situation"]) == 1 and llc["situation"][0].startswith("To abandon")
    assert len(llc["other_type"]) == 8                                     # heading, six documents, abandoning
    partners = _by_need(chat("documents to liquidate a general partnership")["services"][0])
    assert "all partners" in partners["always"][1] and not any("extraordinary" in t for t in partners["always"])


def test_an_additional_requirement_keeps_its_condition(chat):
    unknown = _by_need(chat("renew a work permit under the investment law, what documents?")["services"][0])
    assert any("only to Joint Stock Companies" in t for t in unknown["situation"])
    assert not any(t.startswith("A photocopy of the ratified general meeting") for t in unknown["always"])
    assert any("only to Joint Stock Companies" in t for t in _by_need(chat("and for an LLC?")["services"][0])["other_type"])
    assert any("only to Joint Stock Companies" in t for t in _by_need(chat("and for a joint stock company?")["services"][0])["always"])


def test_a_general_question_never_gives_a_list_with_holes(chat):
    chat("عاوز افتح شركه")
    r = chat("شركة توصية بالأسهم")
    assert all(s["complete"] for s in r["services"]) and {"requirements", "fees", "service_time_place"} <= kinds(r)
    parts = [(x["part"], x["parts"]) for x in r["services"][0]["sections"] if x["content_type"] == "requirements"]
    assert parts == [(n, 6) for n in range(1, 7)]


@pytest.mark.parametrize("text", ["يعني محتاج ايه بالظبط", "طب المطلوب مني إيه؟", "So what exactly do I need?", "ممكن تلخصلي الكلام ده؟", "مش فاهم", "in short?"])
def test_asking_to_be_clearer_keeps_the_subject(chat, text):
    chat(LLC_DOCS)
    r = chat(text)
    assert codes(r) == ["I.A"] and "requirements" in kinds(r) and "fees" not in kinds(r) and r["about"] == LLC_DOCS


def test_needing_something_else_is_a_new_question(chat):
    chat(LLC_DOCS)
    assert "I.A" not in codes(chat("محتاج ايه عشان اطلع رخصة قيادة"))
    assert codes(chat("محتاج ايه عشان أجدد إقامة مستثمر")) == ["V.D"]


def test_a_heading_with_nothing_left_under_it_is_not_required(chat):
    def heading(question):
        lines = [x for s in chat(question)["services"][0]["sections"] for x in s["lines"]]
        return next(x for x in lines if x["text"].startswith("2. Bank Attestation Letter")), lines
    llc, lines = heading(LLC_DOCS)
    assert llc["not_for"] and not next(x for x in lines if x["text"].startswith("11. Using in-kind"))["not_for"]   # has an LLC point
    assert not heading("What documents are required to establish a joint stock company?")[0]["not_for"]


def test_nested_points_keep_their_headings(chat):
    """Capital increase: the LLC points come after the joint stock ones, partly in the next part of the list."""
    r = chat("documents to amend an LLC")
    assert codes(r) == ["III.A"]
    sections = r["services"][0]["sections"]
    lines = [x for s in sections for x in s["lines"]]
    for start in ("(b) Corporate issued", "(c) Corporate issued", "13. In respect of share/stock"):
        assert [x["not_for"] for x in lines if x["text"].startswith(start)] in ([None], [None, None])
    item = next(t for b in r["services"][0]["checklists"] for i in b["items"] if "full payment of the increase" in (t := "\n".join(ga._evidence_lines(i))))
    assert item.startswith("5)") and "For limited liability companies:" in item and "joint stock" not in item


def test_a_paired_service_with_nothing_to_show_is_left_out(chat):
    r = chat("What documents are required to establish a joint stock company?")
    assert r["services"] and all(s["sections"] or s["shared_with"] for s in r["services"])


def test_numbers_are_compared_across_scripts():
    assert ga._numbers("١٬٥٠٠ جنيه و٢٫٥٪") == ga._numbers("EGP 1,500 and 2.5%") == {"1500", "2.5"}


@pytest.mark.parametrize("answer", ["not json", '{"points": "x"}', '{"points": [], "service": "X.Z"}'])
def test_a_bad_summary_is_dropped(chat, monkeypatch, request, answer):
    r = chat(LLC_DOCS)
    monkeypatch.setenv("CIVICFLOW_LLM", "ollama")
    monkeypatch.setitem(qu.PROVIDERS, "ollama", lambda *a: answer)
    assert ga.summarize(request.node.nodeid, r["turn"])["points"] == []


def test_the_answer_stands_when_the_model_is_offline(chat, monkeypatch, request):
    def down(*a):
        raise OSError("connection refused")
    r = chat(LLC_DOCS)
    monkeypatch.setenv("CIVICFLOW_LLM", "groq")
    monkeypatch.setitem(qu.PROVIDERS, "groq", down)
    assert ga.summarize(request.node.nodeid, r["turn"]) == {"turn": r["turn"], "points": [], "reason": "unavailable"}
    monkeypatch.setenv("CIVICFLOW_LLM", "none")
    assert ga.summarize(request.node.nodeid, r["turn"])["reason"] == "off"


def test_a_summary_for_an_older_answer_is_refused(chat, request):
    old = chat(LLC_DOCS)["turn"]
    chat("and the fees?")
    with pytest.raises(ga.ExpiredChat):
        ga.summarize(request.node.nodeid, old)


# ---------------------------------------------------------------- HTTP
@pytest.fixture(scope="module")
def http():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    import main
    return TestClient(main.app)


def test_the_api_runs_a_conversation(http, monkeypatch):
    monkeypatch.setenv("CIVICFLOW_LLM", "none")
    a = http.post("/api/ask", json={"message": "عايز أفتح شركة"}).json()
    b = http.post("/api/ask", json={"session_id": a["session_id"], "choice": "limited_liability_company"}).json()
    assert codes(b) == ["I.A"] and b["session_id"] == a["session_id"]
    assert http.post("/api/ask/summary", json={"session_id": a["session_id"], "turn": b["turn"]}).json()["points"] == []


def test_the_api_reports_problems_clearly(http, monkeypatch):
    assert http.post("/api/ask", json={"message": "  "}).status_code == 422
    assert http.post("/api/ask", json={"session_id": "gone", "choice": "I.A"}).status_code == 409
    assert http.post("/api/ask/summary", json={"session_id": "gone", "turn": 1}).status_code == 409
    def broken(*a, **k):
        raise rt.RouterError("gafi_service_catalog does not exist; run: python service_index.py build")
    monkeypatch.setattr(ga._router, "retrieve", broken)
    r = http.post("/api/ask", json={"message": LLC_DOCS})
    assert r.status_code == 503 and "service_index.py build" in r.json()["detail"]
