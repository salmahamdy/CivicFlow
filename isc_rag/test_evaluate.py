"""python -m pytest test_evaluate.py"""
import json
from collections import Counter

import pytest
from pydantic import ValidationError
from qdrant_client import QdrantClient

import evaluate as ev
from test_router import CHUNKS, load
from test_service_index import FAKE

QUERIES = ev.load_queries(ev.DATA / "eval_queries.jsonl", CHUNKS)      # also checks every label and fact against the guide


def query(**kw):
    return ev.EvalQuery(**{**dict(id="x", author="t", query="q", language="en", tags=["checklist"], expected="answer", services=["I.A"],
                                  content_types=["requirements"], facts=[]), **kw})


def chunk(i, service="I.A", kind="requirements", text=""):
    return dict(chunk_id=str(i), applies_to_services=[service], content_type=kind, text=text)


def test_question_set_covers_what_was_asked_for():
    assert len(QUERIES) >= 30 and len({q.query for q in QUERIES}) == len(QUERIES)
    for split in ("dev", "test"):
        qs = [q for q in QUERIES if q.split == split]
        assert {q.language for q in qs} == {"en", "ar", "arz", "mixed"}
        assert {q.expected for q in qs} == {"answer", "clarify", "out_of_scope"}
        tags = Counter(t for q in qs for t in q.tags)
        assert all(tags[t] for t in ("checklist", "abbreviation", "multi", "ambiguous", "out_of_scope"))


def test_metrics_by_hand():
    q = query(facts=["alpha", "beta"])
    got = [chunk(9, "II.A"), chunk(1, text="alpha"), chunk(8, kind="fees"), chunk(2)]
    r = ev.metrics(q, got, got, {"1", "2", "3"})
    assert r == dict(service_top1=0.0, service_p5=.75, chunk_p5=.5, chunk_r5=pytest.approx(2 / 3), mrr=.5, hit5=1.0,
                     completeness=pytest.approx(2 / 3), facts=.5)
    nothing = ev.metrics(q, [], [], {"1"})
    assert nothing["service_p5"] == nothing["mrr"] == nothing["completeness"] == nothing["facts"] == 0


def test_only_the_first_five_count_at_five():
    got = [chunk(i, "II.A") for i in range(5)] + [chunk(6)]
    r = ev.metrics(query(), got, got, {"6"})
    assert r["hit5"] == r["mrr"] == r["chunk_r5"] == 0 and r["completeness"] == 1


def test_bad_labels_are_rejected(tmp_path):
    with pytest.raises(ValidationError):
        query(services=[])
    for change, message in ((dict(services=["I.Z"]), "unknown services"), (dict(facts=["not in the guide"]), "fact not found")):
        path = tmp_path / "q.jsonl"
        path.write_text(json.dumps(query(**change).model_dump()))
        with pytest.raises(ValueError, match=message):
            ev.load_queries(path, CHUNKS)


def test_evaluation_runs_and_budgets_are_equal():
    c = load(QdrantClient(":memory:"), FAKE)
    result = ev.evaluate(c, FAKE, [q for q in QUERIES if q.id in ("q03", "q15", "q51", "q60")], CHUNKS)
    rows = {r["id"]: r for r in result["rows"]}
    assert rows["q03"]["correct"] and rows["q03"]["metrics"]["hierarchical"]["completeness"] == 1
    assert not rows["q51"]["metrics"] and set(rows["q03"]["latency_ms"]) == set(rows["q03"]["metrics"])
    text = ev.report(result, "dev")
    assert "| hierarchical |" in text and "Latency" in text and ev.report(result, "test") == ""
    json.dumps(result)
