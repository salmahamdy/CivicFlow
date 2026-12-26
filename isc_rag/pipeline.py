#!/usr/bin/env python3
"""Stages 1-5: raw PDF -> page text -> cleaning -> semantic chunks -> metadata.

    python pipeline.py isc-guide.pdf [--source-url URL] [--out data]

Writes data/pages.jsonl (cleaned text per page) and data/chunks.jsonl.
The PDF is opened read-only and its SHA-256 is stored on every chunk.
"""
import argparse, hashlib, json, re, uuid
from collections import OrderedDict
from pathlib import Path
import pymupdf

HERE = Path(__file__).parent
MAX_CHARS = 1300          # body size; keeps chunk + breadcrumb under E5's 512 tokens
DOC = dict(
    doc_id="gafi-isc-guide-2026-en",
    doc_title="Investor Service Center Procedural Guidebook 2026 (English translation)",
    authority="General Authority for Investment and Free Zones (GAFI)",
    authority_abbr="GAFI", country="EG",
    version="2026", version_date="2026-10-19",
    language="en", is_translation=True, authoritative_language="ar",
)
GREEN_TITLE, GREEN_FLOW, GREEN_HEAD = 0x538135, 0x385623, 0x669900
BULLETS = "▪•◼●"

HEADS = [
    (r"(I\. )?Required Documents\b.*", "requirements"),
    (r"(II\. )?(Steps|Procedures)", "procedure"),
    (r"(III\. )?Fees", "fees"),
    (r"Notes?", "notes"),
    (r"Instructions related to the PDF Copy", "submission_instructions"),
    (r"Service Description", "description"),
    (r"Code of Conduct and Guidelines for Mobile Food Units", "conditions"),
    (r"License Term and Payable Fees", "fees"),
    (r"Licensing Guides Available on Track License Platform", "notes"),
]

# ---------------------------------------------------------------- stage 1: extraction
def page_lines(page):
    out = []
    for b in page.get_text("dict")["blocks"]:
        for l in b.get("lines", []):
            spans = [s for s in l["spans"] if s["text"].strip()]
            if not spans:
                continue
            s = max(spans, key=lambda s: len(s["text"]))
            box = pymupdf.Rect(spans[0]["bbox"])
            for q in spans:
                box |= pymupdf.Rect(q["bbox"])
            out.append(dict(text="".join(x["text"] for x in l["spans"]).strip(),
                            box=box, size=s["size"], color=s["color"]))
    return out

def merge_rows(lines, max_gap=60):
    """Justified Word text is stored as many fragments per visual row; rejoin them."""
    rows = []
    for l in sorted(lines, key=lambda l: (l["box"].y0 + l["box"].y1, l["box"].x0)):
        for r in reversed(rows[-6:]):
            ov = min(r["box"].y1, l["box"].y1) - max(r["box"].y0, l["box"].y0)
            if ov > .55 * min(r["box"].height, l["box"].height) and \
               max(r["box"].x0, l["box"].x0) - min(r["box"].x1, l["box"].x1) < max_gap:
                r["parts"].append(l); r["box"] = r["box"] | l["box"]
                break
        else:
            rows.append(dict(parts=[l], box=l["box"]))
    for r in rows:
        r["parts"].sort(key=lambda l: l["box"].x0)
        big = max(r["parts"], key=lambda l: len(l["text"]))
        r.update(text=" ".join(p["text"] for p in r["parts"]), size=big["size"], color=big["color"])
    return rows

# ---------------------------------------------------------------- stage 2: cleaning
def tidy(t):
    t = t.replace("\u00a0", " ").replace("\u00ad", "").replace("\uf0b7", "•").replace("\uf0a7", "▪")
    t = re.sub(r"\s+", " ", t).strip()
    t = re.sub(r"(?<=\w)- (?=[a-z])", "-", t)          # "non- confusion" -> "non-confusion"
    t = re.sub(r"\s+([,.;:)])", r"\1", t).replace("( ", "(")
    return t.replace("Methods/Place s of Payment", "Methods/Places of Payment")

def is_furniture(l, h):
    return l["box"].y0 > h - 64 or re.match(r"^Page \| \d+$", l["text"]) is not None

def cluster_boxes(rows):
    """Group the short centred lines of a flow diagram into its text boxes."""
    boxes = []
    for r in sorted(rows, key=lambda r: r["box"].y0):
        cx = (r["box"].x0 + r["box"].x1) / 2
        for b in boxes:
            if r["box"].y0 - b["box"].y1 < 9 and abs(cx - (b["box"].x0 + b["box"].x1) / 2) < 32:
                b["rows"].append(r["text"]); b["box"] = b["box"] | r["box"]
                break
        else:
            boxes.append(dict(rows=[r["text"]], box=r["box"]))
    return boxes

FLOW_TEXT = {}    # page -> steps read off the page, for free-form diagrams that geometry cannot order
FLOW_ORDER = {}   # page -> order of boxes sorted by x, for diagrams that are not simple arcs
FLOW_ORDER_FILE = HERE / "flow_order.json"
if FLOW_ORDER_FILE.exists():
    _f = json.loads(FLOW_ORDER_FILE.read_text())
    FLOW_ORDER = {int(k): v for k, v in _f["order"].items()}
    FLOW_TEXT = {int(k): v for k, v in _f["text"].items()}

def table_rows(tab):
    """Fill merged cells down, drop blank rows."""
    rows, prev = [], None
    for raw in tab.extract():
        row = [None if c is None else tidy(c) for c in raw]
        if not any(row):
            continue
        if prev and len(prev) == len(row):
            row = [p if c is None else c for c, p in zip(row, prev)]
        rows.append(row); prev = row
    return rows

def extract_page(page, images):
    """Return ordered elements: line | table | panel | flow | image_text."""
    H = page.rect.height
    lines = [l for l in page_lines(page) if not is_furniture(l, H)]
    els, unknown = [], []
    inside = lambda l, r: r.contains(pymupdf.Point((l["box"].x0 + l["box"].x1) / 2, (l["box"].y0 + l["box"].y1) / 2))

    tabs = page.find_tables(strategy="lines_strict").tables
    orphan = [l for l in lines if l["text"] == "Service Description" and l["size"] < 12
              and not any(inside(l, pymupdf.Rect(t.bbox)) for t in tabs)]
    for o in orphan:                                        # p.202: header row drawn without closed rules
        top = o["box"].y0 - 8
        end = min([t.bbox[1] for t in tabs if t.bbox[1] > top] + [top + 60]) - 2
        clip = pymupdf.Rect(40, top, 572, end)
        for t in page.find_tables(clip=clip).tables[:1]:
            rows = [r for r in table_rows(t)]
            keep = [i for i, h in enumerate(rows[0]) if h]
            els.append(dict(kind="table", y=top, rows=[[r[i] for i in keep] for r in rows]))
            lines = [l for l in lines if not inside(l, clip)]
    for t in tabs:
        r = pymupdf.Rect(t.bbox)
        if t.col_count < 2:
            continue
        els.append(dict(kind="table", y=r.y0, rows=table_rows(t)))
        lines = [l for l in lines if not inside(l, r)]

    flows = []
    for im in page.get_image_info(hashes=True):
        spec = images.get(im["digest"].hex())
        r = pymupdf.Rect(im["bbox"])
        if spec is None:
            unknown.append(im["digest"].hex()); continue
        if spec["kind"] == "text":
            els.append(dict(kind="image_text", y=r.y0, text=spec["text"]))
        elif spec["kind"] == "panel":
            cut = r.x0 + r.width * spec["split"]
            live = [l for l in lines if inside(l, r)]
            if im["bbox"][3] - im["bbox"][1] > 370:          # p.53: body text sits under the place box
                live = [l for l in live if l["box"].x0 >= cut - 5]
            ids = {id(l) for l in live}
            lines = [l for l in lines if id(l) not in ids]
            rows = merge_rows(live)
            left = [q["text"] for q in rows if q["box"].x1 <= cut + 8]
            right = [q["text"] for q in rows if q["box"].x1 > cut + 8 and q["text"] != "Service Time"]
            els.append(dict(kind="panel", y=r.y0,
                            place=tidy(" ".join(filter(None, [spec["place"], *left]))) or None,
                            time=join_lines(right) if right else spec["time"] or ("not stated in the guide" if spec["split"] == 1 else None)))
        elif spec["kind"] == "flow":
            flows.append(r)

    if page.number + 1 in FLOW_TEXT:
        f = FLOW_TEXT[page.number + 1]
        top = min(l["box"].y0 for l in lines if l["text"].startswith(tuple(f["anchors"])))
        end = min([l["box"].y0 for l in lines if l["text"].startswith("Notes:") and l["box"].y0 > top] + [9999])
        lines = [l for l in lines if not top - 2 <= l["box"].y0 < end - 2]
        els.append(dict(kind="flow", y=flows[0].y1, steps=f["steps"])); flows = []
    for r in flows:
        zone = pymupdf.Rect(0, r.y0 - 75, page.rect.width, r.y1 + 100)
        def in_flow(l):
            if not inside(l, zone) or re.match(r"^(Fees|Notes?|Steps):?$|^Free of charge", l["text"]) \
                    or l["box"].width > (420 if l["color"] == GREEN_FLOW else 340):
                return False
            if l["color"] == GREEN_FLOW or (l["color"] == GREEN_HEAD and l["text"][0] not in BULLETS and "Instructions" not in l["text"]):
                return True
            return r.y0 - 3 < l["box"].y0 < r.y1 + 90 and l["box"].x1 < 566 and not re.match(r"^\d+\.", l["text"]) \
                and (l["box"].x1 < 230 or l["box"].x0 > 230)
        got = [l for l in lines if in_flow(l)]
        ids = {id(l) for l in got}
        lines = [l for l in lines if id(l) not in ids]
        boxes = sorted(cluster_boxes(merge_rows(got, 14)), key=lambda b: (b["box"].x0 + b["box"].x1) / 2)
        order = FLOW_ORDER.get(page.number + 1, range(len(boxes)))
        steps = [tidy(" ".join(boxes[i]["rows"])) for i in order if i < len(boxes)]
        els.append(dict(kind="flow", y=r.y1, steps=steps))

    if page.number + 1 == 224:                              # borderless two-column table
        els += service_time_table(lines); lines = [l for l in lines if 13 <= l["size"] < 16]
    for r in merge_rows(lines):
        els.append(dict(kind="line", y=(r["box"].y0 + r["box"].y1) / 2, x=r["box"].x0, text=tidy(r["text"]),
                        size=r["size"], color=r["color"]))
    els.sort(key=lambda e: e["y"])
    return els, unknown

def service_time_table(lines):
    is_time = lambda l: re.fullmatch(r"Same day|\d+ hours", l["text"]) is not None
    body = [l for l in lines if l["size"] < 13]                  # larger type below the table is the vision/goal text
    right = [l for l in body if is_time(l)]
    left = [l for l in body if not is_time(l)]
    items = []
    for r in merge_rows([l for l in left if "Service Description" not in l["text"]]):
        if r["text"][0] in BULLETS or not items:
            items.append(dict(t=[r["text"].lstrip(BULLETS + " ")], y0=r["box"].y0, y1=r["box"].y1))
        else:
            items[-1]["t"].append(r["text"]); items[-1]["y1"] = r["box"].y1
    rows = [["Service Description", "Service Time"]]
    for it in items:
        mid = (it["y0"] + it["y1"]) / 2
        near = min(right, key=lambda l: abs((l["box"].y0 + l["box"].y1) / 2 - mid))
        rows.append([tidy(" ".join(it["t"])), tidy(near["text"])])
    return [dict(kind="table", y=60, rows=rows)]

ITEM = re.compile(rf"^([{BULLETS}]|\d+[.)](?!\d)|\([a-z]\)|\([ivx]+\)|[a-z]\)|[ivx]+\)|[-−] )\s*")
def join_lines(texts):
    paras = []
    for t in texts:
        t = tidy(t)
        if not t:
            continue
        if not paras or ITEM.match(t) and paras[-1][-1:] not in ",(":
            paras.append(t)
        elif paras[-1] and paras[-1].strip() in BULLETS:
            paras[-1] = paras[-1] + " " + t
        else:
            paras[-1] = tidy(paras[-1] + " " + t)
    return "\n".join(paras)

# ---------------------------------------------------------------- stage 3: semantic chunking
def head_type(e):
    if e["color"] in (0xFFFFFF, 0xD9D9D9):                    # "Notes:" bands inside a requirements box
        return None
    t = e["text"].rstrip(": ").strip()
    return next((k for rx, k in HEADS if re.fullmatch(rx, t) and len(t) < 110), None)

def build_blocks(pages):
    """Walk the document and group elements into (section, service, content_type) blocks."""
    blocks, sec, svc, cur, last = [], ("0", "About this guide"), None, None, None
    special = False
    def start(kind, page, heading=None):
        nonlocal cur
        cur = dict(section=sec, service=svc, type=kind, heading=heading, items=[])
        blocks.append(cur)
    for pno, els in pages:
        if 3 < pno < 12 or pno in (1, 3):                      # cover, photos, contents; p.11 repeats p.186
            continue
        big = [e["text"] for e in els if e["kind"] == "line" and e["size"] > 30]
        if big:
            m = re.match(r"^([IVX]+)\.\s*(.+)$", tidy(" ".join(big)))
            sec, svc, cur, last = (m[1], m[2]), None, None, None
            els = [e for e in els if not (e["kind"] == "line" and e["size"] > 30)]
        if pno == 225:
            sec, svc, cur = ("0", "About this guide"), ("contacts", "ISC contacts"), None
        if pno == 226:
            continue
        foot = False
        for e in els:
            if e["kind"] == "line":
                if e["size"] >= 14 and e["color"] == GREEN_TITLE and not head_type(e):
                    if last == "title" and not re.match(r"^\([A-Z]\)", e["text"]):
                        svc = (svc[0], tidy(svc[1] + " " + e["text"]))
                    else:
                        m = re.match(r"^\(([A-Z])\)\s*(.+)$", e["text"])
                        svc = (m[1], m[2]) if m else ("", e["text"])
                    last, cur = "title", None
                    continue
                last = None
                if e["text"].startswith("Additional Required Documents in Special Cases"):
                    special = True; continue
                if re.match(r"^\([AB]\) .*Process:$", e["text"]):
                    start("procedure", pno, e["text"].rstrip(":")); continue
                k = head_type(e)
                if k and special:
                    start(k, pno, "Additional Required Documents in Special Cases"); special = foot = False
                    continue
                if k:
                    start(k, pno, e["text"].rstrip(": ")); foot = False
                    continue
                if re.match(r"^\(\d\) ", e["text"]) and e["size"] < 10:
                    foot = True
                    host = next((b for b in reversed(blocks) if b["type"] == "fees" and b["service"] == svc), None)
                    if host is None or host is not cur:
                        host = host or cur
                    host.setdefault("footnotes", OrderedDict())[e["text"][:3]] = e["text"][4:]
                    fkey, fhost = e["text"][:3], host
                    continue
                if foot and e["size"] < 10:
                    fhost["footnotes"][fkey] = tidy(fhost["footnotes"][fkey] + " " + e["text"]); continue
                if cur is None:
                    start("requirements" if sec[0] == "X" else "overview", pno)
                if cur["type"] == "service_time_place":
                    start("notes", pno)
                cur["items"].append((pno, "line", e["text"]))
                continue
            last = None
            if e["kind"] == "table":
                if pno == 224: cur = None
                if cur is None or cur["type"] != "fees":
                    prevt = next((b for b in reversed(blocks) if b["type"] == "fees" and b["service"] == svc), None)
                    if prevt and prevt["section"] == sec: cur = prevt
                    else: start("fees" if sec[0] != "XI" else "service_time_place", pno)
                cur["items"].append((pno, "table", e["rows"]))
            elif e["kind"] == "flow":
                if e["steps"]:
                    host = next((b for b in reversed(blocks) if b["type"] == "procedure" and b["service"] == svc
                                 and b["section"] == sec), None)
                    keep = cur
                    if host is None:
                        start("procedure", pno); host = cur
                    host["items"].append((pno, "flow", e["steps"]))
                    if keep is not None and keep is not host: cur = keep
            elif e["kind"] == "panel":
                keep = cur
                host = next((b for b in reversed(blocks) if b["type"] == "service_time_place" and b["service"] == svc
                             and b["section"] == sec), None)
                if host is None:
                    start("service_time_place", pno); host = cur
                host["items"].append((pno, "panel", e))
                cur = keep
            elif e["kind"] == "image_text":
                if cur is None: start("overview", pno)
                cur["items"].append((pno, "para", e["text"]))
    return [b for b in blocks if b["items"]]

LAWCOL = "Payable Fee under Law 159/1981"
def table_units(tables, footnotes):
    """One unit per fee row, every value labelled by its column header."""
    units, header, multi = [], None, None
    for pno, rows in tables:
        rows = [list(r) for r in rows]
        if header and len(header) == len(rows[0]) and not re.search(r"Description|Fees per|Type of", rows[0][0] or ""):
            # table continues from the previous page: heal the row cut by the page break
            if not rows[0][0]:
                u = units[-1]
                cells = [c for c in rows[0][1:-1] if c]
                u["cells"][header[2]] = tidy(u["cells"][header[2]] + " " + " ".join(cells)); u["pages"].add(pno)
                rows = rows[1:]
            for r in rows:
                if not r[-1]: r[-1] = units[-1]["cells"].get(header[-1], "")
        else:
            header = [c or "" for c in rows[0]]; rows = rows[1:]
            if len(set(header)) == 1 or not all(header):
                header = [header[0], "License term", "Fee"][:len(header)]
        for r in rows:
            units.append(dict(cells=OrderedDict(zip(header, [c or "" for c in r])), pages={pno}))
    out = []
    for u in units:
        c = [(k, v) for k, v in u["cells"].items() if v]
        head, rest = c[0], c[1:]
        txt = f"- {head[1]}: " + "; ".join(f"{k}: {v}" for k, v in rest)
        refs = [n for n in footnotes if n in txt]
        out.append(dict(text=txt, pages=u["pages"], cells=dict(u["cells"]), refs=refs))
    return out

def split_long(text, limit):
    parts, buf = [], ""
    for s in re.split(r"(?<=[.;:])\s+(?=[A-Z(\"“])", text):
        if buf and len(buf) + len(s) > limit:
            parts.append(buf); buf = s
        else:
            buf = f"{buf} {s}".strip()
    return parts + [buf]

def block_units(b):
    """Atomic units (a whole numbered requirement, a fee row, a diagram) that are never cut mid-sentence."""
    units, lines, tables = [], [], []
    def flush():
        nonlocal lines
        paras = []
        for pno, t in lines:
            if not paras or t.startswith(("An Additional Requirement", "The company must acknowledge", "+ EGP")) or (ITEM.match(t) and not paras[-1]["text"].endswith((",", "("))) or paras[-1]["text"].endswith(":") and t[0].isupper():
                paras.append(dict(text=t, pages={pno}))
            else:
                paras[-1]["text"] = tidy(paras[-1]["text"] + " " + t); paras[-1]["pages"].add(pno)
        for p in paras:
            top = re.match(r"^\d+[.)]", p["text"]) or not ITEM.match(p["text"])
            if units and not top and units[-1].get("grow"):
                units[-1]["subs"].append(p)
            else:
                units.append(dict(text=p["text"], pages=p["pages"], subs=[], grow=True))
        lines = []
    for pno, kind, v in b["items"]:
        if kind == "line":
            lines.append((pno, v)); continue
        flush()
        if kind == "table": tables.append((pno, v))
        elif kind == "para": units.append(dict(text=v, pages={pno}, subs=[]))
        elif kind == "flow":
            units.append(dict(text="Process diagram: " + " ".join(f"({i}) {s}" for i, s in enumerate(v, 1)), pages={pno}, subs=[]))
        elif kind == "panel":
            t = "\n".join(filter(None, [v["time"] and f"Service time: {v['time']}", v["place"] and f"Service place: {v['place']} (ISC)"]))
            units.append(dict(text=t, pages={pno}, subs=[], time=v["time"], place=v["place"]))
    flush()
    out = []
    for u in units:
        full = "\n".join([u["text"]] + ["  " + s["text"] for s in u["subs"]])
        if len(full) <= MAX_CHARS:
            pg = set(u["pages"]).union(*[s["pages"] for s in u["subs"]])
            out.append({**u, "text": full, "pages": pg}); continue
        lead = u["text"] if len(u["text"]) < 260 else re.split(r"(?<=[.:])\s", u["text"])[0][:260]
        pieces = [(t, u["pages"]) for t in split_long(u["text"], MAX_CHARS)]
        for s in u["subs"]:
            pieces += [("  " + t, s["pages"]) for t in split_long(s["text"], MAX_CHARS - len(lead) - 20)]
        buf, pg, parent = "", set(), None
        for t, p in pieces:
            if buf and len(buf) + len(t) + 1 > MAX_CHARS:
                out.append(dict(text=buf, pages=pg)); buf, pg = lead + " (continued)", set()
                if parent and not re.match(r"^\s*\([a-z]\)", t):       # keep "(c) ... by in-kind shares:" with its bullets
                    buf += "\n" + parent
            if re.match(r"^\s*\([a-z]\).*:$", t): parent = t
            elif re.match(r"^\s*\([a-z]\)", t): parent = None
            buf = f"{buf}\n{t}".strip("\n"); pg = pg | set(p)
        out.append(dict(text=buf, pages=pg))
    if tables:
        tail = [u for u in out if u["text"].startswith("+ EGP")]
        out = [u for u in out if u not in tail]
        out += table_units(tables, b.get("footnotes", {})) + tail
    return out

def make_chunks(blocks):
    chunks = []
    for b in blocks:
        fn = b.get("footnotes", {})
        groups, cur = [], None
        for u in block_units(b):
            if cur and cur["n"] + len(u["text"]) + 1 <= MAX_CHARS:
                cur["u"].append(u); cur["n"] += len(u["text"]) + 1
            else:
                cur = dict(u=[u], n=len(u["text"])); groups.append(cur)
        if len(groups) > 1 and groups[-1]["n"] < 260 and groups[-1]["n"] + groups[-2]["n"] < MAX_CHARS + 220:
            last = groups.pop(); groups[-1]["u"] += last["u"]          # no orphan tails
        used = set()
        for i, g in enumerate(groups):
            refs = sorted({r for u in g["u"] for r in u.get("refs", [])})
            if i == len(groups) - 1:
                refs += [r for r in fn if r not in refs and r not in used]
            used |= set(refs)
            text = "\n".join(u["text"] for u in g["u"])
            if refs:
                text += "\nFootnotes: " + " ".join(f"{r} {fn[r]}" for r in refs)
            chunks.append(dict(block=b, text=text, part=i + 1, parts=len(groups),
                               pages=sorted(set().union(*[u["pages"] for u in g["u"]])),
                               fee_rows=[u["cells"] for u in g["u"] if "cells" in u],
                               time=next((u["time"] for u in g["u"] if u.get("time")), None),
                               place=next((u["place"] for u in g["u"] if u.get("place")), None)))
    return chunks

# ---------------------------------------------------------------- stage 5: metadata
STRUCT = OrderedDict([
    ("joint_stock_company", r"joint[- ]stock compan"),
    ("limited_liability_company", r"limited liability compan|\bLLCs?\b"),
    ("partnership_limited_by_shares", r"partnerships? limited by shares"),
    ("single_member_company", r"single[- ]member compan|\bSMCs?\b"),
    ("general_partnership", r"general partnership|general(/| and | or )limited partnership"),
    ("limited_partnership", r"(?<!general )limited partnerships?(?! by)"),
    ("sole_proprietorship", r"sole proprietorship"),
    ("foreign_company_branch", r"foreign compan(y|y’s|y's|ies)( commercial)? branch|foreign bank branch|foreign company branch"),
    ("representative_office", r"representative offices?"),
    ("free_zone_company", r"free zones? (compan|framework)|companies operating within the free zone"),
])
LAWS = OrderedDict([
    ("law_72_2017", r"72/2017|investment law"), ("law_159_1981", r"159/1981|companies law"),
])
AGENCY = OrderedDict([
    ("GAFI", r"\bGAFI\b"), ("Financial Regulatory Authority", r"\bFRA\b|Financial Regulatory"),
    ("Commercial Register", r"Commercial Regist(er|ry)"), ("Bar Association", r"Bar Association"),
    ("Real Estate Registration and Notarization Department", r"RERND|Real Estate Registration"),
    ("Customs Authority", r"Customs Authority"), ("Egyptian Tax Authority", r"Tax Authority|Tax Office"),
    ("Ministry of Foreign Affairs", r"Ministry of Foreign Affairs"), ("Passports Office", r"Passports"),
    ("Work Permits Office", r"Work Permits Office"), ("MCDR", r"\bMCDR\b"),
    ("National Food Safety Authority", r"NFSA|National Food Safety"),
])
def tag(table, text):
    return [k for k, rx in table.items() if re.search(rx, text, re.I)]

LABEL = dict(requirements="Required documents", procedure="Steps", fees="Fees", notes="Notes", overview="Overview",
             submission_instructions="Instructions for the PDF copy", description="Service description",
             service_time_place="Service time and place", conditions="Conditions and code of conduct")
BOILER = re.compile(r"(?:\d+\.\s*|▪\s*)?You can request or get printed any documents you do not have via papers@gafinet\.org\.eg or WhatsApp\.?")

ANY_STRUCT = re.compile(r"Partnerships/ ?Sole Proprietorships|^Corporations/Partnerships")
# The p.19-20 table is printed once, under I.B, but its rows and footnotes also price LLCs and partnerships limited by
# shares (service I.A), and I.E (single member companies) has no fee table of its own.
FEE_19_STRUCT = ("joint_stock_company", "limited_liability_company", "partnership_limited_by_shares", "single_member_company")

def enrich(raw, sha, fname, url):
    out, seen = [], {}
    boiler_pages, kept = set(), []
    for c in raw:
        if c["block"]["type"] == "notes" and BOILER.search(c["text"]):
            rest = tidy(BOILER.sub("", c["text"]))
            boiler_pages |= set(c["pages"])
            if not re.search(r"[A-Za-z]{3}", rest): continue
            c["text"] = re.sub(r"^2\. ", "", BOILER.sub("", c["text"]).strip())
        kept.append(c)
    kept.append(dict(block=dict(section=("0", "About this guide"), service=("documents", "Requesting missing documents"),
                                type="notes", heading=None), part=1, parts=1, pages=sorted(boiler_pages),
                     text="For any service in this guide: you can request or get printed any documents you do not have via papers@gafinet.org.eg or WhatsApp.",
                     fee_rows=[], time=None, place=None))
    for c in kept:
        b = c["block"]; no, st = b["section"]; code, title = b["service"] or ("", "")
        if no == "0" and not title: title = "Disclaimer and translation notes" if c["pages"] == [2] else st
        title = title or st
        key = (b["type"], re.sub(r"\W+", " ", c["text"]).lower())
        ref = f"{no}.{code}" if code else no
        if b["type"] in ("submission_instructions", "notes", "overview") and key in seen:   # same text under many services
            d = seen[key]
            d["applies_to_services"].append(ref); d["pages"] = sorted(set(d["pages"]) | set(c["pages"]))
            continue
        basis = [] if ANY_STRUCT.search(title) or no in "0 V VI VIII".split() and not re.search("Foreign|Representative|Free Zone", title) else tag(STRUCT, title)
        if ref in ("V.H", "V.I", "V.J", "V.K", "V.L"): basis = []      # "Foreigners/Foreign workers of companies": any company
        if ref == "III.K": basis = ["general_partnership", "limited_partnership"]
        if ref == "I.B" and b["type"] == "fees": basis = list(FEE_19_STRUCT)
        mentioned = tag(STRUCT, c["text"])
        crumb = f"{st} > {title} > {LABEL[b['type']]}" if title != st else f"{st} > {LABEL[b['type']]}"
        if b.get("heading") and (len(b["heading"]) > 26 or "Process" in b["heading"]) and b["type"] in ("requirements", "procedure"): crumb += f" ({b['heading']})"
        rec = dict(chunk_id="", text=c["text"], breadcrumb=crumb, content_type=b["type"],
                   section_no=no, section_title=st, service_code=ref, service_title=title,
                   applies_to_services=["I.A", "I.B", "I.E"] if ref == "I.B" and b["type"] == "fees" else [ref], pages=c["pages"], page_start=0, page_end=0,
                   part=c["part"], parts=c["parts"],
                   legal_structures=basis or ["any"],
                   legal_structures_mentioned=mentioned,
                   governing_laws=tag(LAWS, title + " " + c["text"]), agencies=tag(AGENCY, c["text"]),
                   service_time=c["time"], service_place=c["place"], fee_rows=c["fee_rows"],
                   **DOC, source_url=url[0], source_url_scope=url[1], source_file=fname, source_sha256=sha)
        seen[key] = rec; out.append(rec)
    for i, r in enumerate(out):
        r["page_start"], r["page_end"] = r["pages"][0], r["pages"][-1]
        r["content_hash"] = hashlib.sha256((r["breadcrumb"] + r["text"]).encode()).hexdigest()
        r["chunk_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, f"{r['doc_id']}/{r['version_date']}/{r['service_code']}/{r['content_type']}/{r['content_hash']}"))
        extra = "Also covers incorporation of limited liability companies and partnerships limited by shares.\n" \
            if len(r["applies_to_services"]) == 3 and r["service_code"] == "I.B" else ""
        r["embedding_text"] = f"{r['breadcrumb']}\n{extra}{r['text']}"
    return out

def page_text(els):
    out = []
    for e in els:
        k = e["kind"]
        if k == "line": out.append(e["text"])
        elif k == "table": out += [" | ".join(c or "" for c in r) for r in e["rows"]]
        elif k == "flow": out.append("[diagram] " + " -> ".join(e["steps"]))
        elif k == "panel": out.append(f"[panel] Service time: {e['time']} | Service place: {e['place']}")
        else: out.append("[image text] " + e["text"])
    return "\n".join(out)

def run(pdf, out, url=None):
    data = Path(pdf).read_bytes(); sha = hashlib.sha256(data).hexdigest()
    images = json.loads((HERE / "image_text.json").read_text())
    doc = pymupdf.open(stream=data, filetype="pdf")
    pages = [(p.number + 1, extract_page(p, images)[0]) for p in doc]
    raw = make_chunks(build_blocks(pages))
    name = re.sub(r"^[0-9a-f]{8}-", "", Path(pdf).name)
    chunks = enrich(raw, sha, name, (url, "document") if url else ("https://www.gafi.gov.eg", "publisher_site"))
    out = Path(out); out.mkdir(exist_ok=True, parents=True)
    dump = lambda f, rows: (out / f).write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    dump("pages.jsonl", [dict(page=n, text=page_text(e)) for n, e in pages]); dump("chunks.jsonl", chunks)
    return pages, chunks

if __name__ == "__main__":
    a = argparse.ArgumentParser(); a.add_argument("pdf"); a.add_argument("--source-url"); a.add_argument("--out", default="data")
    a = a.parse_args()
    pages, chunks = run(a.pdf, a.out, a.source_url)
    print(f"{len(pages)} pages -> {len(chunks)} chunks in {a.out}/chunks.jsonl")
