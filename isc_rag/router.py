#!/usr/bin/env python3
"""Hierarchical retrieval: question -> services -> their chunks -> cited evidence.

    python router.py "What documents are required to establish an LLC?"
    python router.py "عايز أفتح شركة" [--llm groq|ollama] [--url http://localhost:6333] [--json]

1. query_understanding reads the question.                 2. INTENT_SERVICES lists the services an intent can mean.
3. Company type, renewal and law narrow that list.         4. If several remain, dense and BM25 search must agree on the
   same first service; otherwise the user is asked.        5. Only chunks that apply to the chosen services are read.
RRF scores order results. They are never compared with a threshold.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from enum import Enum
from typing import Iterable, Literal

from pydantic import BaseModel, ConfigDict
from qdrant_client import QdrantClient, models as m

import index as ix
import query_understanding as qu
import service_index as si
from query_understanding import Intent, QueryUnderstanding
from service_catalog import COLLAPSED, ContentType, LegalStructure, ServiceRecord, load_services
from service_index import Mode, ServiceFilter, TextEmbedder

# Which services an intent can refer to. Codes are checked against the catalog when the router starts.
INTENT_SERVICES: dict[Intent, tuple[str, ...]] = {
    Intent.ESTABLISH: ("I.A", "I.B", "I.C", "I.D", "I.E", "V.P"),
    Intent.RATIFY: ("II.A", "II.B", "II.C", "II.D", "II.E", "II.F", "III.A", "III.B"),
    Intent.AMEND: ("III.A", "III.B", "III.C", "III.D", "III.M", "III.N", "V.Q"),
    Intent.CHANGE_STRUCTURE: ("III.E", "III.O", "III.P"),
    Intent.CHANGE_LAW: ("III.F", "III.G"),
    Intent.MERGE: ("III.H", "III.Q"),
    Intent.SPLIT: ("III.I",),
    Intent.LIQUIDATE: ("III.J", "III.K", "III.R"),
    Intent.DEREGISTER: ("III.K", "III.L", "V.R"),
    Intent.BRANCH: ("II.D", "IV.F", "IV.I", "IV.J", "V.M"),
    Intent.CUSTOMS: ("IV.A", "IV.B", "IV.C", "IV.E", "IV.Q", "V.A"),
    Intent.SHARES: ("IV.P",),
    Intent.WORK_PERMIT: ("V.I", "V.J", "V.K", "V.L", "V.N", "V.O", "V.S", "V.T"),
    Intent.RESIDENCE: ("V.C", "V.D"),
    Intent.ENTRY_VISA: ("V.B", "V.H"),
    Intent.FOREIGN_WORKERS: ("V.H",),
    Intent.DOMESTIC_WORKER: ("V.E", "V.F", "V.G"),
    Intent.PUBLISH: ("VI.A", "VI.B", "VI.C", "VI.D", "VI.E", "VI.F", "VI.G", "VI.H"),
    Intent.LAND: ("VII.A",),
    Intent.INCENTIVES: ("VIII.A", "VIII.B", "VIII.C"),
    Intent.LICENSING: ("IX", "X"),
}
RENEWALS = {"V.D", "V.G", "V.J", "V.L", "V.O", "V.T"}
PERMITS = {Intent.WORK_PERMIT, Intent.RESIDENCE, Intent.DOMESTIC_WORKER}
# The guide splits one job over two services: together they are the answer, not alternatives.
COMPLEMENTARY: tuple[frozenset[str], ...] = (frozenset({"I.A", "I.B"}), frozenset({"I.B", "I.E"}), frozenset({"III.J", "III.K"}))
# These structures have services of their own, so a service open to "any" structure is not an alternative.
DEDICATED = {"single_member_company", "sole_proprietorship", "foreign_company_branch", "representative_office"}
# Which resolution is being ratified. The titles share most of their words, so search alone confuses them.
RESOLUTIONS: tuple[tuple[str, str], ...] = (
    (r"extraordinary|egms?|غير (?:ال)?عاديه", "III.A"),
    (r"capital increase|increase\w* (?:\w+ ){0,2}capital|زياده (?:ال)?راس", "III.B"),
    (r"(?:list|members) of (?:the )?(?:members of )?(?:the )?board|board (?:of directors )?(?:members|list)|(?:قايمه|قوايم|اعضاء) (?:\w+ )?مجلس", "II.E"),
    (r"(?:shareholders?|partners?)'? lists?|list of (?:shareholders|partners)|(?:قايمه|قوايم) (?:ال)?(?:مساهمين|شركاء)", "II.F"),
    (r"all partners|جماعه (?:ال)?شركاء|branch|فرع", "II.D"),
    (r"board|مجلس (?:ال)?اداره|مجالس (?:ال)?اداره", "II.B"),
    (r"manager(?:ial|'s)? (?:decision|resolution)|قرار(?:ات)? (?:ال)?(?:مدير|اداريه)", "II.C"),
    (r"ordinary|[oa]gms?|general (?:assembly|meeting)|جمعي[هت]\w{0,2} (?:ال)?(?:عامه|عموميه)", "II.A"),
)
PUBLISHING_TOPICS: tuple[tuple[str, str], ...] = (
    (r"re-?publish\w*|اعاده (?:ال)?نشر", "VI.B"), (r"consolidated|مجمعه|مجمع", "VI.C"),
    (r"authenticat\w*|foreign affairs|توثيق|خارجيه", "VI.H"), (r"free[- ]zones?|مناطق (?:ال)?حره", "VI.E"),
    (r"merg\w+|split\w*|legal (?:structure|form)|conversion|اندماج|دمج|انقسام|تقسيم|شكل (?:ال)?قانوني|تحول", "VI.G"),
    (r"ceo|chief executive|قرارات رييس|رييس (?:ال)?هييه", "VI.F"), (r"amend\w*|modif\w+|chang\w+|تعديل|تعديلات", "VI.D"),
    (r"incorporat\w+|new compan(?:y|ies)|establish\w*|تاسيس", "VI.A"),
)
CUSTOMS_TOPICS: tuple[tuple[str, str], ...] = (
    (r"invoices?|فواتير", "IV.A"), (r"unified|2%|(?:فيه|ضريبه|تعريفه) (?:ال)?(?:جمركيه )?(?:ال)?موحده", "IV.B"),
    (r"port|ميناء|مواني", "IV.E"), (r"temporar\w+|releas\w+|افراج|موقوفات", "V.A"),
    (r"certificates?|raw materials|spare parts|شهاده|خامات|قطع (?:ال)?غيار", "IV.C"), (r"cars?|vehicles?|سياره|عربيه", "IV.Q"),
)
STRUCTURED = {Intent.ESTABLISH, Intent.AMEND, Intent.LIQUIDATE, Intent.DEREGISTER, Intent.WORK_PERMIT, Intent.MERGE,
              Intent.BRANCH, Intent.CHANGE_STRUCTURE, Intent.SHARES, Intent.RATIFY}
CONTENT_ORDER: tuple[str, ...] = ("overview", "description", "requirements", "conditions", "procedure", "fees",
                                  "service_time_place", "submission_instructions", "notes")
ALWAYS_WITH: dict[str, tuple[str, ...]] = {"requirements": ("submission_instructions", "conditions")}
SECTION_INTRO = {"VI": "VI"}                                  # rules printed once for the whole publishing section
PREMIER = re.compile(r"(?<!\w)(?:premier (?:unit|service)|vip|fast[- ]track|(?:ال)?خدم(?:ه|ات) (?:ال)?مميزه|مسار (?:ال)?سريع)(?!\w)")
CONTACT = re.compile(r"(?<!\w)(?:hotline|phone(?: number)?|contact|e-?mail|website|social media|(?:ال)?خط (?:ال)?ساخن|رقم (?:ال)?(?:تليفون|هاتف|خدمه)|"
                     r"تواصل|اتواصل|(?:ال)?موقع (?:ال)?(?:رسمي|الكتروني)|ايميل)(?!\w)")


class Status(str, Enum):
    ANSWERED = "answered"
    PARTIAL = "partially_answered"               # some of several requests still need clarification
    CLARIFY = "needs_clarification"
    OUT_OF_SCOPE = "out_of_scope"


class Citation(BaseModel):
    chunk_id: str
    doc_title: str
    authority: str
    pages: list[int]
    version: str
    version_date: str
    source_file: str
    source_url: str
    source_url_scope: str


class Condition(BaseModel):
    """A line of the evidence that is limited to certain legal structures."""
    text: str
    legal_structures: list[LegalStructure]
    includes_requested: bool | None              # None when unknown: no structure named, or a free-zone rule


class Evidence(BaseModel):
    text: str
    content_type: ContentType
    heading: str
    part: int
    parts: int
    special_case: bool                           # "Additional Required Documents in Special Cases"
    applies_to_services: list[str]
    shared_from: str | None                      # the service it is printed under, when that is another one
    conditions: list[Condition]
    citation: Citation


class ServiceEvidence(BaseModel):
    service_code: str
    service_title: str
    title_ar: str | None
    legal_structures: list[LegalStructure]
    selected_by: Literal["rules", "search_agreement", "user"]
    complete: bool                               # every part of the requested content is present
    no_separate_section: list[ContentType]              # requested, but not printed as a section of its own
    listed_under: list[str]                      # services above that already hold evidence shared with this one
    evidence: list[Evidence]


class Option(BaseModel):
    value: str                                   # a legal structure, a law or a service code, depending on `reason`
    label: str
    label_ar: str | None
    service_codes: list[str]                     # what choosing it leads to


class Clarification(BaseModel):
    reason: Literal["intent", "legal_structure", "governing_law", "service"]
    question: str
    options: list[Option]


class RetrievalResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Status
    understanding: QueryUnderstanding
    services: list[ServiceEvidence] = []
    clarifications: list[Clarification] = []
    guide_information: list[Evidence] = []       # contacts and section-wide rules
    notices: list[str] = []


class Answers(BaseModel):
    """What the user said in reply to a clarification, or in a follow-up. It completes the original question."""
    model_config = ConfigDict(extra="forbid")
    legal_structure: LegalStructure | None = None
    governing_law: qu.Law | None = None
    service_codes: list[str] = []                # used only where the router offered these services as options
    content_types: list[ContentType] = []


class RouterError(RuntimeError):
    """The indexes, the catalog and the routing table do not agree."""


class _Request(BaseModel):
    """One thing the user asked for; a question can hold several."""
    intent: Intent
    structure: LegalStructure | None
    query: str


class _Decision(BaseModel):
    codes: list[str] = []
    by: Literal["rules", "search_agreement", "user"] = "rules"
    clarification: Clarification | None = None


QUESTIONS: dict[str, tuple[str, str]] = {
    "intent": ("What would you like to do?", "ما الخدمة التي تريدها؟"),
    "legal_structure": ("Which type of company or establishment is it?", "ما نوع الشركة أو المنشأة؟"),
    "governing_law": ("Is the company under the Investment Law (72/2017) or the Companies Law (159/1981)?",
                      "هل الشركة خاضعة لقانون الاستثمار (72 لسنة 2017) أم لقانون الشركات (159 لسنة 1981)؟"),
    "service": ("Which of these services do you mean?", "أي من هذه الخدمات تقصد؟"),
}


STRUCTURE_LABELS: dict[str, tuple[str, str]] = {
    "limited_liability_company": ("Limited liability company (LLC)", "شركة ذات مسئولية محدودة"),
    "joint_stock_company": ("Joint stock company (JSC)", "شركة مساهمة"),
    "single_member_company": ("Single member company (SMC)", "شركة الشخص الواحد"),
    "partnership_limited_by_shares": ("Partnership limited by shares", "شركة توصية بالأسهم"),
    "general_partnership": ("General partnership", "شركة تضامن"),
    "limited_partnership": ("Limited partnership", "شركة توصية بسيطة"),
    "sole_proprietorship": ("Sole proprietorship", "منشأة فردية"),
    "foreign_company_branch": ("Branch of a foreign company", "فرع شركة أجنبية"),
    "representative_office": ("Representative office", "مكتب تمثيل"),
}
LAW_LABELS: dict[str, tuple[str, str]] = {
    "law_72_2017": ("Investment Law (72/2017)", "قانون الاستثمار (72 لسنة 2017)"),
    "law_159_1981": ("Companies Law (159/1981)", "قانون الشركات (159 لسنة 1981)"),
}


class _CachedQueries:
    """One question is searched several ways; embed it once."""
    def __init__(self, embedder: TextEmbedder) -> None:
        self.embedder, self.cache = embedder, {}

    def passages(self, texts: list[str]) -> list[list[float]]:
        return self.embedder.passages(texts)

    def query(self, text: str) -> list[float]:
        if text not in self.cache:
            self.cache[text] = self.embedder.query(text)
        return self.cache[text]


def _words(text: str) -> set[str]:
    return {re.sub(r"^(?:[وفبل]?ال|لل|[لب])(?=\w{3})", "", w) for w in ix.tokens(qu.normalize(text)) if len(w) > 2}


class Router:
    def __init__(self, client: QdrantClient, embedder: TextEmbedder, services: Iterable[ServiceRecord] | None = None,
                 llm: qu.LLM | None = None) -> None:
        self.client, self.embedder, self.llm = client, embedder, llm
        self.catalog = {s.service_code: s for s in (services if services is not None else load_services())}
        used = {c for codes in INTENT_SERVICES.values() for c in codes} | {"XI"}
        if unknown := used - set(self.catalog):
            raise RouterError(f"the routing table names services that are not in the catalog: {sorted(unknown)}")
        for name, build in ((si.COLLECTION, "service_index.py"), (ix.COLLECTION, "index.py")):
            if not client.collection_exists(name):
                raise RouterError(f"{name} does not exist; run: python {build} build")

    # ------------------------------------------------------------ public entry point
    def retrieve(self, query: str, k: int = 8, answers: Answers | None = None) -> RetrievalResult:
        """All matching chunks when the question names what it wants (documents, fees, steps, time);
        otherwise the k most relevant chunks of the chosen services. `answers` holds the user's replies so far."""
        u = qu.understand(query, self.llm)
        if answers:
            u = with_answers(u, answers)
        search = _CachedQueries(self.embedder)
        norm = qu.normalize(query)
        if PREMIER.search(norm) and Intent.PUBLISH not in u.intents:
            decisions = [_Decision(codes=["XI"])]
        elif u.intents:
            decisions = [self._decide(r, u, norm, search) for r in self._requests(u, norm)]
        else:
            if CONTACT.search(norm) and not u.legal_structures:
                info = self._guide_chunks(["0.contacts", "0.documents"])
                return RetrievalResult(status=Status.ANSWERED, understanding=u, guide_information=info, notices=self._notices(u, info))
            decision = self._decide_without_intent(u, query, search)
            if decision is None:
                return RetrievalResult(status=Status.OUT_OF_SCOPE, understanding=u)
            decisions = [decision]
        if answers and answers.service_codes:
            decisions = [self._picked(d, answers.service_codes) for d in decisions]

        chosen: dict[str, str] = {}
        for d in decisions:
            for code in d.codes:
                chosen.setdefault(code, d.by)
        questions = [d.clarification for d in decisions if d.clarification]
        clarifications = [c for i, c in enumerate(questions) if c not in questions[:i]]
        services = self._evidence(chosen, u, query, k, search)
        intros = sorted({SECTION_INTRO[self.catalog[c].section_no] for c in chosen if self.catalog[c].section_no in SECTION_INTRO})
        info = self._guide_chunks(intros) if intros else []
        status = Status.CLARIFY if not chosen else Status.PARTIAL if clarifications else Status.ANSWERED
        everything = [e for s in services for e in s.evidence] + info
        return RetrievalResult(status=status, understanding=u, services=services, clarifications=clarifications,
                               guide_information=info, notices=self._notices(u, everything))

    @staticmethod
    def _picked(d: _Decision, picked: list[str]) -> _Decision:
        """Accept the user's choice only among the services that were offered."""
        offered = [c for o in d.clarification.options for c in o.service_codes] if d.clarification else []
        codes = [c for c in picked if c in offered]
        return _Decision(codes=codes, by="user") if codes else d

    # ------------------------------------------------------------ stage 1: services
    def _requests(self, u: QueryUnderstanding, norm: str) -> list[_Request]:
        out: list[_Request] = []
        several = len(u.intents) > 1
        own = self._structures_by_intent(u, norm)
        for intent in u.intents:
            if intent is Intent.CHANGE_STRUCTURE:
                structures: list[str | None] = [u.legal_structure]
            elif intent in STRUCTURED and u.legal_structures:
                structures = list(own.get(intent, u.legal_structures))
            else:
                structures = [None]
            for s in structures:
                split = several or len(structures) > 1
                query = u.normalized_query if not split else qu._normalized_query(
                    "", [intent], [s] if s else [], u.governing_law, u.is_renewal and intent in PERMITS)
                out.append(_Request(intent=intent, structure=s, query=query))
        return out

    @staticmethod
    def _structures_by_intent(u: QueryUnderstanding, norm: str) -> dict[Intent, list[str]]:
        """"Fees to open an LLC and to close a rep office": give each company type to the request it is mentioned with."""
        intents = [i for i in u.intents if i in STRUCTURED]
        if len(intents) < 2 or len(u.legal_structures) < 2:
            return {}
        where = {(e.field, e.value): norm.find(e.text) for e in u.evidence}
        start = {i: where.get(("intent", i.value), 0) for i in intents}
        out: dict[Intent, list[str]] = {}
        for s in u.legal_structures:
            at = where.get(("legal_structure", s), 0)
            before = [i for i in intents if start[i] <= at]
            out.setdefault(max(before, key=start.get) if before else min(intents, key=start.get), []).append(s)
        return out

    def _decide(self, r: _Request, u: QueryUnderstanding, norm: str, search: _CachedQueries) -> _Decision:
        codes = self._narrow(r, u, norm)
        if not codes:                                         # the guide deregisters an LLC through liquidation, so offer that
            other = r.model_copy(update={"intent": Intent.LIQUIDATE}) if r.intent is Intent.DEREGISTER else None
            options = self._narrow(other, u, norm) if other else INTENT_SERVICES[r.intent]
            return _Decision(clarification=self._ask("service", u, options))
        if len(codes) == 1 or any(set(codes) == pair for pair in COMPLEMENTARY):
            return _Decision(codes=codes)
        if r.intent in qu.NEEDS_STRUCTURE and r.structure is None:
            return _Decision(clarification=self._ask_structure(r, u, norm))
        if r.intent is Intent.CHANGE_STRUCTURE:
            return _Decision(clarification=self._ask_structure(r, u, norm))
        if r.intent is Intent.WORK_PERMIT and u.governing_law is None:
            return _Decision(clarification=self._ask_law(r, u, norm))
        if r.intent is Intent.RATIFY:                         # which meeting or decision was not said, and they differ in law
            return _Decision(clarification=self._ask("service", u, codes))
        if best := self._agreed(r.query, search, codes):
            return _Decision(codes=[best], by="search_agreement")
        return _Decision(clarification=self._ask("service", u, codes))

    def _narrow(self, r: _Request, u: QueryUnderstanding, norm: str) -> list[str]:
        """Remove services that contradict something the question states."""
        codes = list(INTENT_SERVICES[r.intent])
        said = lambda pattern: re.search(pattern, norm) is not None
        if r.intent is Intent.CHANGE_STRUCTURE:
            if u.target_legal_structure == "single_member_company":
                return ["III.P"]
            if r.structure == "single_member_company":
                return ["III.O"]
            return ["III.E"] if u.legal_structures else codes
        if r.intent is Intent.RATIFY:
            for pattern, code in RESOLUTIONS:
                if said(rf"(?<!\w)(?:ال|لل|ل|ب)?(?:{pattern})"):
                    if code == "II.A" and not said(r"(?<!extra)ordinary|(?<!\w)ogms?|(?<!غير )(?<!غير ال)عاديه"):
                        return ["II.A", "III.A"]              # a general meeting, but which kind?
                    return [code]
        if r.intent in (Intent.CUSTOMS, Intent.PUBLISH):
            for pattern, code in CUSTOMS_TOPICS if r.intent is Intent.CUSTOMS else PUBLISHING_TOPICS:
                if said(rf"(?<!\w)(?:ال|لل|ل|ب)?(?:{pattern})(?!\w)"):
                    return [code]
        if r.intent is Intent.CHANGE_LAW:
            return ["III.G"] if said(r"free[- ]zone|مناطق (?:ال)?حره|منطقه (?:ال)?حره") else ["III.F"]
        if r.intent is Intent.BRANCH:
            if r.structure == "foreign_company_branch":
                return ["V.M"]
            if said(r"abroad|outside|overseas|خارج|بره"):
                return ["IV.I"]
            if said(r"(?<!\w)(?:ال|ل|لل)?(?:banks?|بنك|بنوك)(?!\w)"):
                return ["IV.J"]
        if r.intent is Intent.INCENTIVES and said(r"progress|موقف"):
            return ["VIII.C"]
        if r.intent is Intent.LICENSING:
            return ["X"] if u.business_activity == "food_truck" or said(r"mobile (?:catering|food)|طعام متنقل") else ["IX"]
        if r.intent is Intent.ENTRY_VISA and said(r"worker|employee|عمال|عامل|موظف"):
            return ["V.H"]
        if r.intent is Intent.ENTRY_VISA and said(r"investor|مستثمر"):
            return ["V.B"]
        if r.intent is Intent.DOMESTIC_WORKER and not u.is_renewal:
            return ["V.F"] if said(r"residen|اقام") else ["V.E"]
        if r.intent in PERMITS:
            codes = [c for c in codes if (c in RENEWALS) == u.is_renewal]
        structures = {c: set(self.catalog[c].legal_structures) for c in codes}
        if r.intent is Intent.WORK_PERMIT:                    # branch and representative-office managers have their own services
            codes = [c for c in codes if structures[c] == ({r.structure} if r.structure in ("foreign_company_branch", "representative_office")
                                                           else {"any"})]
            if u.governing_law:
                codes = [c for c in codes if u.governing_law in self.catalog[c].governing_laws]
        elif r.structure:
            named = [c for c in codes if r.structure in structures[c]]
            own = r.structure in DEDICATED or r.intent is Intent.AMEND and "partnership" in r.structure and "shares" not in r.structure
            codes = named if named and own else [c for c in codes if structures[c] & {r.structure, "any"}]
        elif r.intent in (Intent.MERGE, Intent.SHARES):       # no structure stated: prefer the service that is not limited to one
            codes = [c for c in codes if structures[c] == {"any"}] or codes
        return codes

    def _agreed(self, query: str, search: _CachedQueries, codes: Iterable[str] | None = None) -> str | None:
        """The service that both meaning-based and keyword search put first, else None."""
        filters = ServiceFilter(service_codes=list(codes)) if codes else None
        first = []
        for mode in (Mode.DENSE, Mode.SPARSE):
            hits = si.search_services(self.client, search, query, 1, mode=mode, filters=filters)
            if not hits:
                return None
            first.append(self._valid(hits[0].service.service_code))
        return first[0] if first[0] == first[1] else None

    def _valid(self, code: str) -> str:
        if code not in self.catalog:
            raise RouterError(f"{si.COLLECTION} returned {code}, which is not in the catalog; run: python service_index.py build")
        return code

    def _decide_without_intent(self, u: QueryUnderstanding, query: str, search: _CachedQueries) -> _Decision | None:
        """No known intent. Accept a service only if both searches agree and it shares at least two words, and half of all
        words, with the question; offer such services if they disagree. Ask back if the question is about companies at all. Otherwise it is out of scope."""
        rest = qu.normalize(query)
        for rx in (*qu.CONTENT.values(), qu.FILLER):
            rest = rx.sub(" ", rest)
        words = _words(rest)
        if not u.legal_structures and words:
            supported = lambda code: len(shared := words & _words(self.catalog[code].embedding_text)) >= 2 and len(shared) >= len(words) / 2
            best = self._agreed(u.normalized_query, search)
            if best and supported(best):
                return _Decision(codes=[best], by="search_agreement")
            near = [self._valid(h.service.service_code) for h in si.search_services(self.client, search, u.normalized_query, 5)]
            if near := [c for c in near if supported(c)]:
                return _Decision(clarification=self._ask("service", u, near))
        norm = qu.normalize(query)
        about_companies = u.legal_structures or "legal_structure" in u.missing_information or u.business_activity or \
            re.search(rf"(?<!\w)(?:ال|لل)?{qu._CO}(?!\w)|gafi|investor|مستثمر|استثمار", norm)
        if not about_companies and not (u.content_types and not words):      # a bare "fees?" is a question we can ask back
            return None
        options = [c for i in (Intent.ESTABLISH, Intent.AMEND, Intent.LIQUIDATE, Intent.DEREGISTER) for c in INTENT_SERVICES[i]
                   if {*u.legal_structures, "any"} & set(self.catalog[c].legal_structures)] if u.legal_structures else []
        return _Decision(clarification=self._ask("intent", u, dict.fromkeys(options)))

    def _ask(self, reason: str, u: QueryUnderstanding, codes: Iterable[str]) -> Clarification:
        return self._clarify(reason, u, [
            Option(value=c, label=self.catalog[c].service_title, label_ar=self.catalog[c].title_ar, service_codes=[c]) for c in codes])

    def _ask_structure(self, r: _Request, u: QueryUnderstanding, norm: str) -> Clarification:
        """Offer company types, each with the services that naming it would select."""
        options = []
        for name, (label, label_ar) in STRUCTURE_LABELS.items():
            if name == "representative_office" and r.intent is Intent.ESTABLISH:
                continue                                      # a liaison office, not a way to start a business
            codes = self._narrow(r.model_copy(update={"structure": name}), u.model_copy(update={"legal_structures": [name]}), norm)
            if name in DEDICATED:                             # do not offer a sole proprietorship a company service
                codes = [c for c in codes if name in self.catalog[c].legal_structures]
            if codes:
                options.append(Option(value=name, label=label, label_ar=label_ar, service_codes=codes))
        return self._clarify("legal_structure", u, options)

    def _ask_law(self, r: _Request, u: QueryUnderstanding, norm: str) -> Clarification:
        return self._clarify("governing_law", u, [
            Option(value=law, label=label, label_ar=label_ar, service_codes=codes) for law, (label, label_ar) in LAW_LABELS.items()
            if (codes := self._narrow(r, u.model_copy(update={"governing_law": law}), norm))])

    @staticmethod
    def _clarify(reason: str, u: QueryUnderstanding, options: list[Option]) -> Clarification:
        arabic = u.language in (qu.Language.ARABIC, qu.Language.EGYPTIAN, qu.Language.MIXED)
        return Clarification(reason=reason, question=QUESTIONS[reason][arabic], options=options)

    # ------------------------------------------------------------ stage 2: chunks
    def _evidence(self, chosen: dict[str, str], u: QueryUnderstanding, query: str, k: int, search: _CachedQueries) -> list[ServiceEvidence]:
        out: list[ServiceEvidence] = []
        seen: dict[str, str] = {}
        wanted = list(u.content_types)
        # The pair I.A + I.B answers together: one may hold the documents and the other the fees.
        offered = {t for c in chosen for t in self.catalog[c].supported_content_types}
        order = sorted(chosen, key=list(self.catalog).index)
        for code in order:
            service = self.catalog[code]
            types = [t for t in wanted if t in service.supported_content_types]
            absent = [t for t in wanted if t not in offered]
            if wanted:
                fetch = list(dict.fromkeys([*types, *(x for t in types for x in ALWAYS_WITH.get(t, ()))]))
                if absent and "overview" in service.supported_content_types:
                    fetch.append("overview")                  # XI prints its fee in the overview
                payloads = self._scroll([code], fetch) if fetch else []
                if types and not payloads:
                    raise RouterError(f"{ix.COLLECTION} has no chunks for {code}; run: python index.py build")
            else:
                payloads = [h.payload for h in ix.search(self.client, search, query, k, service=code)]
            earlier = sorted({seen[p["chunk_id"]] for p in payloads if p["chunk_id"] in seen})
            complete = bool(wanted) and self._complete(payloads)
            payloads = [p for p in payloads if p["chunk_id"] not in seen]
            seen |= {p["chunk_id"]: code for p in payloads}
            out.append(ServiceEvidence(
                service_code=code, service_title=service.service_title, title_ar=service.title_ar,
                legal_structures=service.legal_structures, selected_by=chosen[code],
                complete=complete, listed_under=earlier, no_separate_section=absent,
                evidence=[self._to_evidence(p, code, u) for p in self._sorted(payloads)]))
        return out

    def _scroll(self, codes: list[str], types: list[str] | None = None, field: str = "applies_to_services") -> list[dict]:
        """Every matching chunk, page by page: no top-K, so a checklist cannot be cut short."""
        must = [m.FieldCondition(key=field, match=m.MatchAny(any=codes))]
        if types:
            must.append(m.FieldCondition(key="content_type", match=m.MatchAny(any=types)))
        out, offset = [], None
        while True:
            points, offset = self.client.scroll(ix.COLLECTION, scroll_filter=m.Filter(must=must), limit=64, offset=offset, with_payload=True)
            out += [p.payload for p in points]
            if offset is None:
                return out

    @staticmethod
    def _special(p: dict) -> bool:
        return "Special Cases" in p["breadcrumb"]

    def _sorted(self, payloads: list[dict]) -> list[dict]:
        return sorted(payloads, key=lambda p: (CONTENT_ORDER.index(p["content_type"]), p["page_start"], self._special(p), p["breadcrumb"], p["part"]))

    @staticmethod
    def _complete(payloads: list[dict]) -> bool:
        parts: dict[tuple, set[int]] = defaultdict(set)
        for p in payloads:
            if p["content_type"] not in COLLAPSED:            # repeated notes are stored once, under one service
                parts[p["service_code"], p["breadcrumb"], p["parts"]].add(p["part"])
        return all(have == set(range(1, key[2] + 1)) for key, have in parts.items())

    def _guide_chunks(self, codes: list[str]) -> list[Evidence]:
        return [self._to_evidence(p, p["service_code"], None) for p in self._sorted(self._scroll(codes, field="service_code"))]

    # ------------------------------------------------------------ evidence
    def _to_evidence(self, p: dict, code: str, u: QueryUnderstanding | None) -> Evidence:
        pages = p["pages"]
        if code in self.catalog and p["content_type"] in COLLAPSED:      # cite the copy printed under this service
            pages = [n for n in pages if n in self.catalog[code].pages] or pages
        return Evidence(
            text=p["text"], content_type=p["content_type"], heading=p["breadcrumb"], part=p["part"], parts=p["parts"],
            special_case=self._special(p), applies_to_services=p["applies_to_services"],
            shared_from=p["service_code"] if p["service_code"] != code else None,
            conditions=structure_conditions(p["text"], u.legal_structures if u else []),
            citation=Citation(pages=pages, **{f: p[f] for f in Citation.model_fields if f != "pages"}))

    @staticmethod
    def _notices(u: QueryUnderstanding, evidence: list[Evidence]) -> list[str]:
        out = []
        if evidence:
            out.append("This is GAFI's English translation of the guide. If it differs from the Arabic original, the Arabic text prevails.")
        if any(c.includes_requested is False for e in evidence for c in e.conditions):
            out.append("Some lines apply only to other legal structures and are marked as such. Do not present them as required.")
        elif any(e.conditions for e in evidence):
            out.append("Some lines apply only to certain legal structures. Keep that condition when quoting them.")
        return out


def with_answers(u: QueryUnderstanding, a: Answers) -> QueryUnderstanding:
    """The same understanding, completed or corrected by what the user replied."""
    structures = [a.legal_structure] if a.legal_structure else u.legal_structures
    law = a.governing_law or u.governing_law
    norm = qu.normalize(u.original_query)
    return u.model_copy(update=dict(
        legal_structures=structures, legal_structure=a.legal_structure or u.legal_structure, governing_law=law,
        content_types=a.content_types or u.content_types,
        normalized_query=qu._normalized_query(norm, u.intents, structures, law, u.is_renewal),
        missing_information=qu._missing(norm, u.intents, structures, law)))


def structure_conditions(text: str, requested: list[str]) -> list[Condition]:
    """Lines that name a legal structure. A heading such as "For joint stock companies:" also covers the lines under it.
    The text itself is never shortened, so nothing is hidden if a line is read differently."""
    out: list[Condition] = []
    heading: list[str] = []
    for line in re.split(r"\n|(?<=[.;)]) (?=\(\d\) )|(?<=Footnotes:) ", text):
        named = [name for _, name, _ in qu._structures(qu.normalize(line))]
        bullet = re.match(r"\s*(?:▪|•|\d+[.)]|\([a-z]\))", line)
        if bullet:
            heading = []
        if named and line.rstrip().endswith(":"):
            heading = named
        scope = named or heading
        if scope:
            out.append(Condition(text=line.strip(), legal_structures=scope,
                                 includes_requested=None if not requested or set(scope) == {"free_zone_company"} and
                                 "free_zone_company" not in requested else bool(set(scope) & set(requested))))
    return out


def marked_text(e: Evidence, structures: list[str]) -> str:
    """The evidence text with a mark after each line that is limited to structures the user did not name."""
    text, names = e.text, " / ".join(STRUCTURE_LABELS[s][0] for s in structures if s in STRUCTURE_LABELS)
    for c in e.conditions:
        if c.includes_requested is False and names:
            text = text.replace(c.text, f"{c.text} [NOT FOR: {names}]", 1)
    return text


def format_result(r: RetrievalResult) -> str:
    """Numbered evidence with page citations, for a prompt or the terminal."""
    lines = [f"status: {r.status.value}"]
    n = 0
    for s in r.services:
        lines.append(f"\n## {s.service_code} {s.service_title}" + (f"\n   {s.title_ar}" if s.title_ar else ""))
        lines.append(f"   complete: {'yes' if s.complete else 'no (most relevant parts)' if not r.understanding.content_types else 'no'}"
                     + (f" | no separate section for: {', '.join(s.no_separate_section)}" if s.no_separate_section else ""))
        if s.listed_under:
            lines.append(f"   shared evidence is listed under {', '.join(s.listed_under)}")
        for e in s.evidence:
            n += 1
            shared = f", shared from {e.shared_from}" if e.shared_from else ""
            lines.append(f"\n[{n}] {e.content_type}{' (special cases)' if e.special_case else ''}, p. {', '.join(map(str, e.citation.pages))}{shared}\n{marked_text(e, r.understanding.legal_structures)}")
    for e in r.guide_information:
        n += 1
        lines.append(f"\n[{n}] {e.heading}, p. {', '.join(map(str, e.citation.pages[:3]))}\n{e.text}")
    for c in r.clarifications:
        lines.append(f"\n? {c.question}")
        lines += [f"   - {o.label}" + (f" / {o.label_ar}" if o.label_ar else "") + f"  ({', '.join(o.service_codes)})" for o in c.options]
    return "\n".join(lines + [f"\nNote: {x}" for x in r.notices])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("query")
    ap.add_argument("--llm", choices=sorted(qu.PROVIDERS), help="model to ask when the rules find no intent")
    ap.add_argument("--url", help="Qdrant server; default is QDRANT_URL, else ./qdrant_data")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("-k", type=int, default=8)
    a = ap.parse_args(argv)
    client = ix.client(a.url)
    try:
        result = Router(client, ix.Embedder(), llm=qu.PROVIDERS[a.llm] if a.llm else None).retrieve(a.query, a.k)
        print(result.model_dump_json(indent=2) if a.json else format_result(result))
    except (RouterError, si.ServiceIndexError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
