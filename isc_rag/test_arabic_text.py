"""python -m pytest test_arabic_text.py            (add ARABIC_PDF=guide-ar.pdf to also check the PDF itself)"""
import json
import os
import re
from collections import Counter
from pathlib import Path

import pytest

import arabic_text as at

PAGES = {r["page"]: r["text"] for r in map(json.loads, (Path(__file__).parent / "data/pages_ar.jsonl").open(encoding="utf-8"))}


def chars(*items):
    return [dict(c=c, bbox=(x0, 0, x1, 10)) for c, x0, x1 in items]


def test_reversed_ligature_is_restored():
    # as stored in the PDF: alef, then the glyph for lam-meem-jeem as jeem, meem (no width), lam (all the width)
    line = chars(("ا", 24, 27), ("ج", 24, 24), ("م", 24, 24), ("ل", 17, 24), ("ل", 13, 17), ("س", 1, 13))
    assert at._logical(at._units(line)) == "المجلس"


def test_latin_ligature_keeps_its_order():
    assert at._logical(at._units(chars(("g", 0, 5), ("a", 5, 10), ("f", 10, 16), ("i", 10, 10)))) == "gafi"


def test_numbers_return_to_their_printed_place():
    line = chars(("٧", 0, 5), ("٢", 5, 10), ("م", 20, 25), ("ق", 25, 30), ("ر", 30, 35))
    assert at.clean(at._logical(at._units(line))) == "رقم 72"


@pytest.mark.parametrize("page,text", [
    (10, "قرارات المجلس الأعلى للاستثمار"), (10, "الصادر برقم 72 لسنة"), (13, "ذات"), (13, "المسئولية المحدودة"),
    (20, "بحد أقصى 2000 جم وبحد أدنى 24 جم + 200 جم"), (40, "270 لسنة 2023"), (60, "papers@gafinet.org.eg"),
    (86, "تصفية شركة الشخص الواحد"), (156, "مكاتب التمثيل"), (179, "خدمة تخصيص العقارات")])
def test_known_text(page, text):
    assert text in PAGES[page]


def test_english_pdf_is_refused(tmp_path, monkeypatch, capsys):
    import pymupdf
    doc = pymupdf.open(); doc.new_page().insert_text((72, 72), "Investor Service Center"); doc.save(tmp_path / "en.pdf")
    out = tmp_path / "pages_ar.jsonl"; out.write_text("previous")
    monkeypatch.setattr("sys.argv", ["arabic_text.py", str(tmp_path / "en.pdf"), "--out", str(out)])
    assert at.main() == 1 and out.read_text() == "previous"
    assert "English" in capsys.readouterr().err


def test_no_reversed_article_remains():
    words = re.findall("[\u0621-\u064a]+", " ".join(PAGES.values()))
    assert not [w for w in words if re.match("(امل|احل|اخل|اجل)[\u0621-\u064a]{3,}", w)]


@pytest.mark.skipif("ARABIC_PDF" not in os.environ, reason="set ARABIC_PDF to the Arabic guide")
def test_every_number_survives():
    import pymupdf
    for p in pymupdf.open(os.environ["ARABIC_PDF"]):
        raw = Counter(re.findall(r"\d+", p.get_text().translate(at.DIGITS)))
        assert raw == Counter(re.findall(r"\d+", PAGES[p.number + 1])), p.number + 1
