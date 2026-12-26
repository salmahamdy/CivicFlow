#!/usr/bin/env python3
"""Correct Arabic text from a born-digital PDF whose text layer is stored in visual order (InDesign exports).

    python arabic_text.py guide-ar.pdf --out data/pages_ar.jsonl

Two defects are repaired from glyph geometry, without a dictionary or OCR:
1. Ligatures. One glyph for several letters is exported with its letters reversed: zero-width letters, then the
   letter that carries the width. "المجلس" would otherwise read "اجمللس".
2. Order. Numbers and Latin text are stored away from where they are printed. Glyphs are re-sorted right to left
   and each number or Latin run is then turned back left to right.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from pathlib import Path
from typing import NamedTuple

import pymupdf

FLAGS = pymupdf.TEXT_PRESERVE_WHITESPACE | pymupdf.TEXT_PRESERVE_LIGATURES
DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
CONTROL = re.compile("[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\u00ad]")


class Unit(NamedTuple):
    x0: float
    x1: float
    text: str


class Line(NamedTuple):
    text: str
    box: tuple[float, float, float, float]
    size: float
    color: int
    font: str


def _units(chars: list[dict]) -> list[Unit]:
    units: list[Unit] = []
    marks: list[tuple[float, str]] = []
    pending = ""                                          # zero-width letters waiting for their ligature's last letter
    for c in chars:
        ch, (x0, _, x1, _) = c["c"], c["bbox"]
        if unicodedata.category(ch) == "Mn":
            marks.append(((x0 + x1) / 2, ch))
        elif x1 - x0 < 0.01 and ch.strip():
            if ch.isascii() and units and not pending:       # Latin "fi" keeps its order: f has the width, then i
                units[-1] = units[-1]._replace(text=units[-1].text + ch)
            else:
                pending += ch
        else:
            units.append(Unit(x0, x1, ch + pending[::-1]))
            pending = ""
    if pending and units:
        units[-1] = units[-1]._replace(text=units[-1].text + pending)
    for x, mark in marks:                                 # vowel marks belong to the letter they are printed over
        letters = [i for i, u in enumerate(units) if u.text.strip()]
        if letters:
            i = min(letters, key=lambda i: abs((units[i].x0 + units[i].x1) / 2 - x))
            units[i] = units[i]._replace(text=units[i].text + mark)
    return units


def _is_ltr(t: str) -> bool:
    return t[0].isdigit() or (t[0].isalpha() and unicodedata.bidirectional(t[0]) == "L")


def _logical(units: list[Unit]) -> str:
    units = sorted((u for u in units if u.text.strip()), key=lambda u: -(u.x0 + u.x1))
    if not units:
        return ""
    out: list[Unit] = []
    i = 0
    while i < len(units):
        if not _is_ltr(units[i].text):
            out.append(units[i]); i += 1
            continue
        j = last = i                                      # extend over joiners only when another LTR glyph follows
        while j + 1 < len(units):
            t, gap = units[j + 1].text, units[j].x0 - units[j + 1].x1
            digits_only = all(not u.text[0].isalpha() for u in units[i:j + 1]) and not t[0].isalpha()
            if gap > (1.5 if digits_only else 6):
                break
            if _is_ltr(t):
                last = j + 1
            elif t not in "./,:@_-&%+'":
                break
            j += 1
        out += reversed(units[i:last + 1])
        i = last + 1
    text, prev = "", None
    for u in out:
        if prev is not None and (max(prev.x0, u.x0) - min(prev.x1, u.x1)) > 1.2:   # a printed gap is a space
            text += " "
        text += u.text
        prev = u
    return text


def clean(text: str) -> str:
    text = CONTROL.sub("", unicodedata.normalize("NFKC", text)).translate(DIGITS)
    text = text.replace("ـ", "").replace("\u05ba", "•")          # stretching line; bullet mapped to a Hebrew mark
    return re.sub(r"\s+", " ", text).strip()


def page_lines(page: pymupdf.Page) -> list[Line]:
    out: list[Line] = []
    for block in page.get_text("rawdict", flags=FLAGS)["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if any(c["c"].strip() for c in s["chars"])]
            if not spans or abs(line["dir"][1]) > 0.1:            # rotated side tab repeating the section name
                continue
            text = clean(_logical(_units([c for s in line["spans"] for c in s["chars"]])))
            if text:
                main = max(spans, key=lambda s: len(s["chars"]))
                out.append(Line(text, tuple(line["bbox"]), main["size"], main["color"], main["font"]))
    return sorted(out, key=lambda l: (round(l.box[1] / 4), -l.box[2]))


def arabic_share(text: str) -> float:
    letters = [c for c in text if c.isalpha()]
    return sum("\u0600" <= c <= "\u06ff" for c in letters) / len(letters) if letters else 0.0


def main() -> int:
    a = argparse.ArgumentParser()
    a.add_argument("pdf"); a.add_argument("--out", default="data/pages_ar.jsonl")
    a = a.parse_args()
    with pymupdf.open(a.pdf) as doc:
        rows = [dict(page=p.number + 1, text="\n".join(l.text for l in page_lines(p))) for p in doc]
    share = arabic_share(" ".join(r["text"] for r in rows))
    if share < 0.5:                                       # wrong file: keep the previous output
        print(f"error: only {share:.0%} of the letters in {a.pdf} ({len(rows)} pages) are Arabic; "
              f"is this the English guide? {a.out} was not changed", file=sys.stderr)
        return 1
    Path(a.out).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print(f"{len(rows)} pages, {sum(not r['text'] for r in rows)} without text -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
