"""Filing HTML -> plain-text statement chunks (inline XBRL stripped), one statement per chunk."""
import re
from dataclasses import dataclass, field

import warnings

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)   # inline XBRL is XHTML; the HTML parser handles it fine

SCALES = {"thousands": 1_000, "millions": 1_000_000, "billions": 1_000_000_000}
_SCALE_PAREN = re.compile(r"\([^()]{0,40}\bin\s+(thousands|millions|billions)\b[^()]{0,80}\)", re.I)
_SCALE_BARE = re.compile(r"\bin\s+(thousands|millions|billions)\b[^.\n|]{0,80}", re.I)
# Wordings without "in" (2026-10-30: ~100 chunks lost their dollar labels): "(millions except per share data)",
# "(millions of dollars, ...)", "($000s omitted)". A parenthetical about shares only does not set the money scale.
_SCALE_WORD_PAREN = re.compile(r"\((?![^()]*\bshares?\s+in\b)[^()]{0,40}?\b(thousands|millions|billions)\b[^()]{0,80}\)", re.I)
_SCALE_000 = re.compile(r"\(\s*(?:in\s+)?\$?\s*(000)'?s?(?:\s+omitted)?\s*\)|\$\s*(000)'?s\b|\bin\s+(000)'?s\b", re.I)
_SHARES_ONLY = re.compile(r"(?<!and )(?<!& )\bshares?\s+in\s+(?:thousands|millions|billions)\b", re.I)   # not the money scale
_SHARE_SCALE = re.compile(r"shares?[^.|;()]{0,40}?\bin\s+(thousands|millions)\b|\$\s*and\s*shares\s+in\s+(thousands|millions)", re.I)
_NUM = re.compile(r"^\$?\s*\(?-?\$?\s*\d[\d,]*(\.\d+)?\)?%?$")

KIND_PATTERNS = {
    "income": [r"net (income|earnings|loss)", r"revenues?|net sales|total sales", r"per (common )?share",
               r"gross (profit|margin)|operating (income|loss)|income from operations", r"income tax|provision for"],
    "balance": [r"total assets", r"total (current )?liabilities", r"(stockholders|shareholders)['’]? ?(equity|deficit)",
                r"total liabilities and", r"cash and cash equivalents"],
    "cashflow": [r"operating activities", r"investing activities", r"financing activities", r"depreciation",
                 # "Net increase in cash", "Net (decrease) increase in cash", "Net increase (decrease) in cash",
                 # "(Decrease)/Increase for year" (2026-10-30: the old pattern missed the bracketed forms)
                 r"net (?:\(?(?:increase|decrease|change)\)?[\s/,]*(?:and\s*)?)+in cash"
                 r"|(?:increase|decrease)\)?\s*for (?:the )?year"],
}
_KIND_RX = {k: [re.compile(p, re.I) for p in v] for k, v in KIND_PATTERNS.items()}
# Only the cash flow statement has all three activity sections. A cash flow statement also contains income-statement
# words (net income, deferred revenue, income taxes), so its margin over "income" can be 1; with all three sections it
# is kept anyway (2026-10-30: the margin rule dropped the cash flow statement in 25 of 60 pilot filings).
_ACTIVITIES = _KIND_RX["cashflow"][:3]


def has_all_activities(rows: list) -> bool:
    labels = " \n".join(r[0] for r in rows)
    return all(rx.search(labels) for rx in _ACTIVITIES)


@dataclass
class Chunk:
    kind: str
    scale: int
    scale_line: str | None
    header_rows: list
    body_rows: list                     # list[list[str]] cells; first cell = row label
    text: str = ""
    share_scale: int | None = None      # "shares in thousands" when it differs from the money scale
    n_candidates: int = 0
    flags: list = field(default_factory=list)


def soup_of(html: str | bytes) -> BeautifulSoup:
    s = BeautifulSoup(html, "lxml")
    for t in s.find_all(["ix:header"]):          # hidden facts/contexts: would leak the answers
        t.decompose()
    for t in s.find_all(style=re.compile(r"display\s*:\s*none", re.I)):
        t.decompose()
    return s


def fix_c1(s: str) -> str:
    """Filings decoded as latin-1 leave C1 control characters (U+0097 for an em dash, U+0092 for an apostrophe...).
    Map them to what cp1252 meant; bytes cp1252 leaves undefined are dropped."""
    def one(m):
        try:
            return bytes([ord(m.group())]).decode("cp1252")
        except UnicodeDecodeError:
            return ""
    return re.sub(r"[\x80-\x9f]", one, s)


def _clean(x: str) -> str:
    x = re.sub(r"\s+", " ", fix_c1(x).replace("\xa0", " ")).strip()
    return re.sub(r"\s+\)", ")", re.sub(r"\(\s+", "(", x))      # inline-XBRL text nodes give "( 1,427 )"


def table_rows(table) -> list:
    """Cells per row, with '$' cells dropped and stray ')' / '%' glued to the previous cell."""
    rows = []
    for tr in table.find_all("tr"):
        cells = []
        for td in tr.find_all(["td", "th"]):
            c = _clean(td.get_text(" ", strip=True))
            if not c or c in {"$", "€", "£"}:
                continue
            if c in {")", "%", ")%"} and cells:
                cells[-1] += c
                continue
            cells.append(c.lstrip("$ ").strip() if re.match(r"^\$\s*[\d(]", c) else c)
        if cells:
            rows.append(cells)
    return rows


def parse_number(cell: str):
    """'(1,234)' -> -1234.0 ; '6.11' -> 6.11 ; '—' / text -> None. Also returns printed decimals."""
    s = _clean(cell)
    if not _NUM.match(s) or s.endswith("%"):
        return None, 0
    neg = "(" in s or "-" in s            # also "$ (1,234)" and "$-5"
    t = re.sub(r"[()$,\s-]", "", s)
    dec = len(t.split(".")[1]) if "." in t else 0
    v = float(t)
    return (-v if neg else v), dec


def _is_year(c: str) -> bool:
    return bool(re.fullmatch(r"(19|20)\d\d", c))


def is_header_row(cells: list) -> bool:
    nums = [c for c in cells[1:] if parse_number(c)[0] is not None]
    return all(_is_year(c) for c in nums) if nums else True


def split_header_body(rows: list):
    i = 0
    while i < len(rows) and is_header_row(rows[i]):
        i += 1
    return rows[:i], rows[i:]


def classify(rows: list):
    labels = " \n".join(r[0] for r in rows)
    n_num = sum(1 for r in rows if any(parse_number(c)[0] is not None for c in r[1:]))
    scores = {k: sum(bool(rx.search(labels)) for rx in rxs) for k, rxs in _KIND_RX.items()}
    kind = max(scores, key=scores.get)
    runner_up = max(v for k, v in scores.items() if k != kind)
    return kind, scores[kind], n_num, scores[kind] - runner_up


def find_scale(table, rows: list):
    """(scale, scale_line): look in the table's first rows, then in the text just before the table."""
    head = " ".join(" ".join(r) for r in rows[:3])
    before = ""
    for s in table.find_all_previous(string=True, limit=25):
        before = _clean(s) + " " + before
    for text in (head, before[-600:]):
        found = scale_in(text)
        if found[1] is not None:
            return found
    return 1, None


def scale_in(text: str):
    """(scale, scale_line) from one piece of text; (1, None) if it states no scale."""
    # mask "shares in thousands" (same length, so match positions still index the original text)
    masked = _SHARES_ONLY.sub(lambda m: " " * len(m.group(0)), text)
    for rx in (_SCALE_PAREN, _SCALE_BARE, _SCALE_WORD_PAREN):
        ms = list(rx.finditer(masked))
        if ms:
            m = ms[-1]
            return SCALES[m.group(1).lower()], _clean(text[m.start():m.end()])
    ms = list(_SCALE_000.finditer(masked))
    if ms:
        return 1_000, _clean(text[ms[-1].start():ms[-1].end()])
    return 1, None


def share_scale_in(text: str):
    m = _SHARE_SCALE.search(text or "")
    return SCALES[(m.group(1) or m.group(2)).lower()] if m else None


def chunk_record(c: Chunk) -> dict:
    """What build_examples stores per chunk, so labelling can be redone without downloading the filing again."""
    return {"kind": c.kind, "scale": c.scale, "share_scale": c.share_scale, "scale_line": c.scale_line,
            "header_rows": c.header_rows, "body_rows": c.body_rows, "flags": c.flags}


def chunk_from_record(d: dict) -> Chunk:
    c = Chunk(d["kind"], d["scale"], d["scale_line"], d["header_rows"], d["body_rows"], flags=list(d.get("flags", [])),
              share_scale=d.get("share_scale"))
    c.text = render(c.scale_line, c.header_rows, c.body_rows)
    return c


def chunk_from_text(kind: str, text: str) -> Chunk:
    """Rebuild a chunk from its rendered text (saved results from before chunks were stored). The scale is read from
    the text only: a scale stated only above the table, and missed then, is not in the excerpt and stays unknown."""
    lines = text.split("\n")
    scale_line = None
    if lines and (_SCALE_PAREN.fullmatch(lines[0]) or _SCALE_BARE.fullmatch(lines[0]) or _SCALE_WORD_PAREN.fullmatch(lines[0])
                  or _SCALE_000.fullmatch(lines[0])):
        scale_line, lines = lines[0], lines[1:]
    rows = [ln.split(" | ") for ln in lines if ln]
    header, body = split_header_body(rows)
    scale, found_line = scale_in(scale_line) if scale_line else scale_in(" ".join(" ".join(r) for r in rows[:3]))
    c = Chunk(kind, scale, scale_line, header, body, flags=[] if found_line else ["scale_missing"])
    c.share_scale = share_scale_in(" ".join([scale_line or ""] + [" ".join(r) for r in rows[:3]]))
    c.text = render(c.scale_line, c.header_rows, c.body_rows)
    return c


def render(scale_line, header_rows, body_rows) -> str:
    lines = ([scale_line] if scale_line else []) + [" | ".join(r) for r in header_rows + body_rows]
    return "\n".join(lines)


def split_to_fit(chunk: Chunk, max_tokens: int, count) -> list:
    """If a statement exceeds max_tokens, split the body and repeat scale line + headers on every part."""
    full = render(chunk.scale_line, chunk.header_rows, chunk.body_rows)
    if count(full) <= max_tokens:
        chunk.text = full
        return [chunk]
    parts, cur = [], []
    for r in chunk.body_rows:
        trial = render(chunk.scale_line, chunk.header_rows, cur + [r])
        if cur and count(trial) > max_tokens:
            parts.append(cur)
            cur = []
        cur.append(r)
    if cur:
        parts.append(cur)
    out = []
    for p in parts:
        c = Chunk(chunk.kind, chunk.scale, chunk.scale_line, chunk.header_rows, p,
                  n_candidates=chunk.n_candidates, flags=chunk.flags + ["split"], share_scale=chunk.share_scale)
        c.text = render(c.scale_line, c.header_rows, p)
        out.append(c)
    return out


def extract_statements(html, min_score: int = 3, min_numeric_rows: int = 8, min_margin: int = 2) -> list:
    """Best table per statement kind (income / balance / cashflow). Returns Chunk objects (unsplit)."""
    soup = soup_of(html)
    best, cand = {}, {k: 0 for k in KIND_PATTERNS}
    for table in soup.find_all("table"):
        rows = table_rows(table)
        if len(rows) < 6:
            continue
        kind, score, n_num, margin = classify(rows)
        if margin < min_margin and kind == "cashflow" and has_all_activities(rows):
            margin = min_margin
        if score < min_score or n_num < min_numeric_rows or margin < min_margin:
            continue                         # multi-year summary tables match several statements: skip them
        cand[kind] += 1
        key = (score, n_num)
        if kind not in best or key > best[kind][0]:
            best[kind] = (key, table, rows)
    chunks = []
    for kind, (_, table, rows) in best.items():
        scale, scale_line = find_scale(table, rows)
        header, body = split_header_body(rows)
        c = Chunk(kind, scale, scale_line, header, body, n_candidates=cand[kind])
        c.share_scale = share_scale_in(" ".join([scale_line or ""] + [" ".join(r) for r in rows[:3]]))
        if scale_line is None:
            c.flags.append("scale_missing")
        chunks.append(c)
    return chunks