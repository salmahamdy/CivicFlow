#!/usr/bin/env python3
"""Service catalog: one validated record per government service, derived from data/chunks.jsonl.

    python service_catalog.py            # write data/services.jsonl
    python service_catalog.py --check    # exit 1 if data/services.jsonl is out of date (for CI)

Everything except `category`, `aliases` and the Arabic titles is copied or computed from chunk metadata.
Arabic titles are the official headings of the Arabic guide (service_titles_ar.json, with its PDF page numbers).
Aliases are search terms curated by hand in service_aliases.json; they are not text from the guide.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import uuid
from collections import defaultdict
from enum import Enum
from pathlib import Path
from typing import Iterable, Literal

from pydantic import AnyHttpUrl, BaseModel, ConfigDict, Field, TypeAdapter, field_validator, model_validator

HERE = Path(__file__).parent
CHUNKS = HERE / "data" / "chunks.jsonl"
SERVICES = HERE / "data" / "services.jsonl"
ALIASES = HERE / "service_aliases.json"
TITLES_AR = HERE / "service_titles_ar.json"

ContentType = Literal["requirements", "procedure", "fees", "service_time_place", "notes", "overview",
                      "submission_instructions", "description", "conditions"]
LegalStructure = Literal["any", "joint_stock_company", "limited_liability_company", "partnership_limited_by_shares",
                         "single_member_company", "general_partnership", "limited_partnership", "sole_proprietorship",
                         "foreign_company_branch", "representative_office", "free_zone_company"]
Law = Literal["law_72_2017", "law_159_1981"]


class Category(str, Enum):
    INCORPORATION = "incorporation"
    MEETINGS = "meetings_and_resolutions"
    AMENDMENTS = "amendments"
    TECHNICAL = "technical_services"
    GOVERNMENTAL = "governmental_services"
    PUBLISHING = "publishing"
    REAL_ESTATE = "real_estate_allocation"
    COMMITTEES = "committees_and_incentives"
    LICENSING = "licensing"
    PREMIER = "premier_unit"


CATEGORY_BY_SECTION: dict[str, Category] = {
    "I": Category.INCORPORATION, "II": Category.MEETINGS, "III": Category.AMENDMENTS, "IV": Category.TECHNICAL,
    "V": Category.GOVERNMENTAL, "VI": Category.PUBLISHING, "VII": Category.REAL_ESTATE, "VIII": Category.COMMITTEES,
    "IX": Category.LICENSING, "X": Category.LICENSING, "XI": Category.PREMIER,
}
GUIDE_SECTION = "0"                                   # disclaimer, contacts, how to request missing documents
INFORMATIONAL: set[str] = {"overview", "notes"}       # a code with nothing else describes no obtainable service
# pipeline.enrich() stores identical text of these types once and merges the pages of every occurrence.
COLLAPSED: set[str] = {"notes", "overview", "submission_instructions"}


class CatalogError(ValueError):
    """The chunks or aliases contradict each other; nothing is written."""


class Chunk(BaseModel):
    """The chunk fields the catalog relies on."""
    model_config = ConfigDict(extra="ignore")
    chunk_id: str
    service_code: str = Field(min_length=1)
    service_title: str = Field(min_length=1)
    section_no: str = Field(min_length=1)
    section_title: str = Field(min_length=1)
    content_type: ContentType
    applies_to_services: list[str] = Field(min_length=1)
    legal_structures: list[LegalStructure] = Field(min_length=1)
    governing_laws: list[Law]
    pages: list[int] = Field(min_length=1)
    doc_id: str
    version: str
    source_url: str

    @property
    def shared(self) -> bool:
        return self.applies_to_services != [self.service_code]


class Aliases(BaseModel):
    model_config = ConfigDict(extra="forbid")
    en: list[str] = []
    ar: list[str] = []

    @model_validator(mode="after")
    def _clean(self) -> "Aliases":
        for lang, values in (("en", self.en), ("ar", self.ar)):
            keys = [v.casefold() for v in values]
            if any(not v or v != v.strip() for v in values) or len(set(keys)) != len(keys):
                raise ValueError(f"blank, untrimmed or repeated '{lang}' alias")
            if any(bool(re.search(r"[\u0600-\u06FF]", v)) != (lang == "ar") for v in values):
                raise ValueError(f"alias in the wrong language list '{lang}'")
        return self


class ArabicTitle(BaseModel):
    model_config = ConfigDict(extra="forbid")
    title_ar: str = Field(pattern=r"[\u0600-\u06FF]")
    pdf_page: int = Field(ge=1)
    conflicts_with_service: bool = False      # the heading describes something else than the service (V.J)
    note: str | None = None


class ServiceRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: str
    service_code: str = Field(pattern=r"^[IVX]+(\.[A-Z])?$")
    service_title: str = Field(min_length=1)
    title_ar: str | None = None
    title_ar_page: int | None = None          # page of the Arabic PDF, not of `pages`
    section_no: str = Field(pattern=r"^[IVX]+$")
    section_title: str = Field(min_length=1)
    category: Category
    legal_structures: list[LegalStructure] = Field(min_length=1)
    governing_laws: list[Law]
    laws_mentioned: list[Law]
    supported_content_types: list[ContentType] = Field(min_length=1)
    shared_content_types: dict[ContentType, list[str]]
    pages: list[int] = Field(min_length=1)
    aliases: Aliases
    doc_id: str
    version: str
    source_url: str
    embedding_text: str = Field(min_length=1)

    @field_validator("source_url")
    @classmethod
    def _url(cls, v: str) -> str:
        TypeAdapter(AnyHttpUrl).validate_python(v)     # validate, but keep the original spelling
        return v

    @model_validator(mode="after")
    def _consistent(self) -> "ServiceRecord":
        if self.service_id != service_id(self.doc_id, self.service_code):
            raise ValueError("service_id does not match doc_id and service_code")
        if self.service_code.split(".")[0] != self.section_no:
            raise ValueError("service_code is outside its section")
        if "any" in self.legal_structures and len(self.legal_structures) > 1:
            raise ValueError("'any' cannot be combined with named legal structures")
        if self.pages != sorted(set(self.pages)) or self.pages[0] < 1:
            raise ValueError("pages must be positive, unique and sorted")
        if not set(self.shared_content_types) <= set(self.supported_content_types):
            raise ValueError("shared content type is not listed as supported")
        return self


def service_id(doc_id: str, code: str) -> str:
    """Stable across runs and guide editions, so re-indexing updates a service instead of duplicating it."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_id}/service/{code}"))


def load_chunks(path: Path = CHUNKS) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def load_aliases(path: Path = ALIASES) -> dict[str, Aliases]:
    return TypeAdapter(dict[str, Aliases]).validate_json(path.read_text(encoding="utf-8"))


def load_titles_ar(path: Path = TITLES_AR) -> dict[str, ArabicTitle]:
    return TypeAdapter(dict[str, ArabicTitle]).validate_json(path.read_text(encoding="utf-8"))


def _single(values: Iterable[str], what: str, code: str) -> str:
    found = list(dict.fromkeys(values))
    if len(found) != 1:
        raise CatalogError(f"{code}: expected one {what}, found {found}")
    return found[0]


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(values))


def exclusion_reason(code: str, own: list[Chunk]) -> str | None:
    if own[0].section_no == GUIDE_SECTION:
        return "guide information (disclaimer, contacts or general note)"
    if {c.content_type for c in own} <= INFORMATIONAL:
        return "section introduction only"
    return None


def _pages(code: str, chunks: list[Chunk], first_page: dict[str, int]) -> list[int]:
    """Own pages, plus shared pages. For collapsed text, keep only the occurrences printed under this service."""
    pages: set[int] = set()
    for c in chunks:
        if c.shared and c.content_type in COLLAPSED:
            for p in c.pages:
                before = [s for s in c.applies_to_services if first_page[s] <= p]
                if before and max(before, key=first_page.__getitem__) == code:
                    pages.add(p)
        else:
            pages.update(c.pages)
    return sorted(pages)


def _embedding_text(title: str, section: str, structures: list[str], aliases: Aliases, title_ar: str | None) -> str:
    """Only what identifies the service; no fees, documents or times, which belong to the detailed chunks."""
    lines = [title, *([title_ar] if title_ar else []), f"Section: {section}"]
    if structures != ["any"]:
        lines.append("Legal structures: " + ", ".join(s.replace("_", " ") for s in structures))
    names = aliases.en + aliases.ar
    if names:
        lines.append("Also known as: " + "; ".join(names))
    return "\n".join(lines)


def build_catalog(chunks: list[Chunk], aliases: dict[str, Aliases],
                  titles_ar: dict[str, ArabicTitle] | None = None) -> tuple[list[ServiceRecord], dict[str, str]]:
    """Return the records in document order, and {code: reason} for the codes that are not services."""
    titles_ar = titles_ar or {}
    own: dict[str, list[Chunk]] = defaultdict(list)
    applicable: dict[str, list[Chunk]] = defaultdict(list)
    for c in chunks:
        own[c.service_code].append(c)
        if c.service_code not in c.applies_to_services:
            raise CatalogError(f"chunk {c.chunk_id} does not apply to its own service {c.service_code}")
        for code in _unique(c.applies_to_services):
            applicable[code].append(c)
    if unknown := set(applicable) - set(own):
        raise CatalogError(f"applies_to_services names unknown services: {sorted(unknown)}")

    first_page: dict[str, int] = {}
    for code, cs in own.items():
        unshared = [c for c in cs if not c.shared]
        if not unshared:
            raise CatalogError(f"{code}: has only shared chunks, so its scope cannot be determined")
        first_page[code] = min(p for c in unshared for p in c.pages)

    records: list[ServiceRecord] = []
    excluded: dict[str, str] = {}
    for code, cs in own.items():
        if reason := exclusion_reason(code, cs):
            excluded[code] = reason
            continue
        unshared = [c for c in cs if not c.shared]
        # IX has two headings: a list of agencies and the licensing service itself. The service heading wins.
        title = _single((c.service_title for c in unshared if c.content_type not in INFORMATIONAL), "service title", code)
        section_no = _single((c.section_no for c in cs), "section number", code)
        if section_no not in CATEGORY_BY_SECTION:
            raise CatalogError(f"{code}: section {section_no} has no category")
        section_title = _single((c.section_title for c in cs), "section title", code)
        # A shared fee table may cover more structures than the service it is printed under, so only
        # unshared chunks define the service's own scope.
        structures = _unique(s for c in unshared for s in c.legal_structures)
        # The pipeline tags title + text, so a law present on every chunk comes from the title.
        # A law on only some chunks is a passing reference, not a statement that it governs the service.
        mentioned = _unique(l for c in unshared for l in c.governing_laws)
        governing = [l for l in mentioned if all(l in c.governing_laws for c in unshared)]
        shared: dict[str, list[str]] = {}
        for c in applicable[code]:
            if c.service_code != code and c.service_code not in shared.setdefault(c.content_type, []):
                shared[c.content_type].append(c.service_code)
        names = aliases.get(code, Aliases())
        heading = titles_ar.get(code)
        if heading and heading.conflicts_with_service:
            heading = None
        records.append(ServiceRecord(
            service_id=service_id(cs[0].doc_id, code), service_code=code, service_title=title,
            title_ar=heading.title_ar if heading else None, title_ar_page=heading.pdf_page if heading else None,
            section_no=section_no, section_title=section_title, category=CATEGORY_BY_SECTION[section_no],
            legal_structures=structures, governing_laws=governing,
            laws_mentioned=[l for l in mentioned if l not in governing],
            supported_content_types=_unique(c.content_type for c in applicable[code]), shared_content_types=shared,
            pages=_pages(code, applicable[code], first_page), aliases=names,
            doc_id=_single((c.doc_id for c in cs), "doc_id", code), version=_single((c.version for c in cs), "version", code),
            source_url=_single((c.source_url for c in cs), "source_url", code),
            embedding_text=_embedding_text(title, section_title, structures, names,
                                                                       heading.title_ar if heading else None)))
    if stray := (set(aliases) | set(titles_ar)) - {r.service_code for r in records}:
        raise CatalogError(f"aliases or Arabic titles for codes that are not services: {sorted(stray)}")
    return records, excluded


def render(records: list[ServiceRecord]) -> str:
    return "".join(json.dumps(r.model_dump(mode="json"), ensure_ascii=False) + "\n" for r in records)


def write_atomic(path: Path, text: str) -> None:
    """A crash part-way leaves the previous catalog intact. Bytes are identical on every OS."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(text.encode("utf-8"))
    os.replace(tmp, path)


def load_services(path: Path = SERVICES) -> list[ServiceRecord]:
    """For the indexer and router: every record is validated again on load."""
    with path.open(encoding="utf-8") as f:
        return [ServiceRecord.model_validate_json(line) for line in f if line.strip()]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chunks", type=Path, default=CHUNKS)
    ap.add_argument("--aliases", type=Path, default=ALIASES)
    ap.add_argument("--titles-ar", type=Path, default=TITLES_AR)
    ap.add_argument("--out", type=Path, default=SERVICES)
    ap.add_argument("--check", action="store_true", help="do not write; fail if the output is out of date")
    a = ap.parse_args(argv)
    records, excluded = build_catalog(load_chunks(a.chunks), load_aliases(a.aliases), load_titles_ar(a.titles_ar))
    text = render(records)
    current = a.out.read_bytes() if a.out.exists() else None
    if a.check:
        ok = current == text.encode("utf-8")
        print(f"{a.out.name} is {'up to date' if ok else 'out of date; run python service_catalog.py'}")
        return 0 if ok else 1
    if current != text.encode("utf-8"):
        write_atomic(a.out, text)
    print(f"{len(records)} services -> {a.out}")
    for code, reason in excluded.items():
        print(f"  excluded {code}: {reason}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
