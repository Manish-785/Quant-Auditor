"""Checks on the BUILT extractor dataset (the design notes sections 6, 7, 7.1, 8). Read-only: it never edits the data.

Six checks, each reported PASS / FAIL / WARN / INFO / SKIP with counts and a few concrete failing examples:
  1 splits      company split and time split (cutoff year), counts per split
  2 leakage     no inline-XBRL / HTML / hidden-header remnants in prompts or spans
  3 contract    targets follow the extractor contract (keys, 22 concepts, value as printed, scale, unit,
                period_start null for balance-sheet facts, period_label from the dates, no generated `filing` block)
  4 grounding   span verbatim in its chunk and contains the printed number; value matches XBRL
                (|value x scale - XBRL| <= 0.5 x scale), when --xbrl is given
  5 duplicates  one fact per (concept, period) per example and per filing; periods told apart by dates
  6 lengths     characters now; tokens with --tokenizer (chat template, prompt + target) against --max-seq-length

The checker is written independently of extractor/ (own number parser, own concept list from the design notes 7.1) so that
it does not inherit the builder's mistakes.

    python scripts/check_extractor_data.py --data data/extractor
    python scripts/check_extractor_data.py --data data/extractor --xbrl data/fundamentals/fundamentals_xbrl.csv.gz
    python scripts/check_extractor_data.py --data data/extractor --xbrl data/companyfacts/        # CIK##########.json files
    python scripts/check_extractor_data.py --data /kaggle/input/qa-extractor-data --tokenizer Qwen/Qwen3-4B-Instruct-2507

Exit code 0 = no FAIL.
"""
import argparse
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

SPLITS = ["train", "val", "test_main", "test_known_company"]
COMPANY_SPLIT = {"train": "train", "test_known_company": "train", "val": "val", "test_main": "test"}
POST_CUTOFF = {"train": False, "val": False, "test_main": True, "test_known_company": True}

# the design notes 7.1 (copied, not imported from extractor/common.py)
INCOME = ["Revenues", "CostOfRevenue", "GrossProfit", "ResearchAndDevelopmentExpense",
          "SellingGeneralAndAdministrativeExpense", "OperatingIncomeLoss", "IncomeTaxExpenseBenefit", "NetIncomeLoss",
          "EarningsPerShareBasic", "EarningsPerShareDiluted", "WeightedAverageNumberOfDilutedSharesOutstanding"]
BALANCE = ["Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
           "LiabilitiesAndStockholdersEquity", "CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent"]
CASHFLOW = ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInInvestingActivities",
            "PaymentsToAcquirePropertyPlantAndEquipment"]
CONCEPTS = INCOME + BALANCE + CASHFLOW
REVENUE_TAGS = ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"]
# Tags the builder also accepts (extractor/common.py TAGS_FOR); not in the contract, so matches through them are counted.
ALIAS_TAGS = {"CostOfRevenue": ["CostOfGoodsAndServicesSold", "CostOfGoodsSold"],
              "StockholdersEquity": ["StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"],
              "EarningsPerShareBasic": ["EarningsPerShareBasicAndDiluted"],
              "EarningsPerShareDiluted": ["EarningsPerShareBasicAndDiluted"]}
PER_SHARE = {"EarningsPerShareBasic", "EarningsPerShareDiluted"}
SHARES = {"WeightedAverageNumberOfDilutedSharesOutstanding"}
INSTANT = set(BALANCE)
UNIT = {c: "USD/shares" if c in PER_SHARE else "shares" if c in SHARES else "USD" for c in CONCEPTS}
FACT_KEYS = {"concept", "value", "scale", "unit", "period_start", "period_end", "period_label", "source_span"}
FILING_KEYS = {"form", "filed_date", "accession"}
SCALE_WORDS = {"thousand": 1_000, "million": 1_000_000, "billion": 1_000_000_000}

LEAK_PATTERNS = {
    "ix: element": r"<\s*/?\s*ix:|\bix:(?:nonfraction|nonnumeric|header|hidden|references|resources|continuation|exclude|footnote|fraction|tuple)\b",
    "xbrl attribute": r"\b(?:contextref|unitref|decimals|scale|format|xmlns(?::\w+)?|name)\s*=\s*[\"']",
    "xbrl prefix / namespace": r"\b(?:us-gaap|dei|xbrli|xbrldi|iso4217|srt|ifrs-full|link|xlink)[:_][A-Za-z]",
    "dei / hidden-header field": r"\b(?:EntityRegistrantName|EntityCentralIndexKey|DocumentFiscalYearFocus|DocumentFiscalPeriodFocus|"
                                 r"DocumentPeriodEndDate|CurrentFiscalYearEndDate|AmendmentFlag|DocumentType)\b|--\d\d-\d\d\b",
    "html tag": r"<\s*/?\s*(?:td|tr|th|table|div|span|p|br|font|b|i|html|body)\b[^>]*>",
    "hidden style": r"display\s*:\s*none",
}


# ----------------------------------------------------------------------------------------------- report
class Report:
    def __init__(self, n_examples=3):
        self.rows, self.n = [], n_examples

    def add(self, section, name, status, detail="", examples=()):
        self.rows.append({"section": section, "check": name, "status": status, "detail": detail,
                          "examples": list(examples)})

    def failed(self):
        return any(r["status"] == "FAIL" for r in self.rows)

    def print(self):
        sec = None
        for r in self.rows:
            if r["section"] != sec:
                sec = r["section"]
                print(f"\n== {sec}")
            print(f"  {r['status']:4s}  {r['check']}" + (f"  [{r['detail']}]" if r["detail"] else ""))
            for e in (r["examples"][: self.n] if r["status"] in ("FAIL", "WARN") else []):
                print(f"          e.g. {e}")
        c = Counter(r["status"] for r in self.rows)
        print("\n" + " ".join(f"{k} {c[k]}" for k in ("PASS", "FAIL", "WARN", "INFO", "SKIP") if c[k]))
        print("SOME CHECKS FAILED" if self.failed() else "NO FAILURES")


def status(bad, warn=False):
    return ("WARN" if warn else "FAIL") if bad else "PASS"


# ----------------------------------------------------------------------------------------------- helpers
def load_examples(data_dir, suffix, splits=SPLITS):
    out = {}
    for s in splits:
        p = Path(data_dir) / f"{s}{suffix}.jsonl"
        if p.exists():
            with p.open(encoding="utf-8") as f:
                out[s] = [json.loads(line) for line in f if line.strip()]
    if not out:
        raise SystemExit(f"no {{split}}{suffix}.jsonl files in {data_dir}")
    return out


def printed_number(cell):
    """Number as printed in a table cell -> (value, decimals); None if the cell is not a single number.
    '(1,234)' -> -1234 ; '$ 6.11' -> 6.11 ; '-5' / '−5' -> -5 ; '12%' / '2024 Q1' / '—' -> None."""
    s = str(cell).strip().replace("−", "-").replace("$", "").replace(" ", "")
    m = re.fullmatch(r"(\()?(-)?(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?(\))?", s)
    if not m:
        return None
    op, minus, ip, frac, cl = m.groups()
    if bool(op) != bool(cl):
        return None
    v = float(ip.replace(",", "") + (frac or ""))
    return (-v if (op or minus) else v), (len(frac) - 1 if frac else 0)


def span_numbers(span):
    """Printed numbers in the value cells of a span ('Label | 1,234 | (5)'); the first cell is the row label."""
    cells = span.split(" | ")
    return [x for x in (printed_number(c) for c in cells[1:]) if x is not None]


def excerpt(prompt):
    return prompt.split("Excerpt:\n", 1)[1] if "Excerpt:\n" in prompt else prompt


def expected_scales(prompt):
    """(money scale, share scale) read from the first two lines of the excerpt (scale line / headers)."""
    head = " ".join(excerpt(prompt).split("\n")[:4]).lower()      # scale line or one of the first header rows
    words = "|".join(SCALE_WORDS)
    shares_rx = (r"shares?[^.|;]{0,40}?\bin\s+(thousand|million|billion)s?\b|\bin\s+(thousand|million|billion)s?[^.|;]{0,15}shares")
    # a shares-only clause ("shares in thousands") does not set the money scale; "$ and shares in millions" does
    money_head = re.sub(r"(?<!and )(?<!& )\bshares?[^.|;]{0,40}?\bin\s+(?:thousand|million|billion)s?\b", " ", head)
    mm = re.search(rf"\bin\s+({words})s?\b|\b({words})s? of (?:u\.?s\.? )?dollars|\([^()]*?\b({words})s\b", money_head)
    money = SCALE_WORDS[mm.group(1) or mm.group(2) or mm.group(3)] if mm else None
    if money is None and re.search(r"\(\s*(?:in\s+)?\$?\s*000'?s?(?:\s+omitted)?\s*\)|\$\s*000'?s\b|\bin\s+000'?s\b", money_head):
        money = 1_000
    m = re.search(shares_rx, head)
    shares = SCALE_WORDS[m.group(1) or m.group(2)] if m else None
    return money, shares


def d(x):
    return date.fromisoformat(str(x)[:10])


def fiscal_end(end):
    """Period ends on Jan 1-7 (52/53-week years) stand for the previous year and quarter (decided 2026-10-30)."""
    e = d(end)
    return date.fromordinal(e.toordinal() - 7) if e.month == 1 and e.day <= 7 else e


def period_label(start, end, form):
    """Label from the dates only: FY / calendar quarter of the period end, Jan 1-7 ends counted in the previous year."""
    e, fe = d(end), fiscal_end(end)
    q = (fe.month - 1) // 3 + 1
    if start is None:
        return f"FY{fe.year}" if form == "10-K" else f"Q{q} {fe.year}"
    n = (e - d(start)).days
    if 350 <= n <= 380:
        return f"FY{fe.year}"
    if 80 <= n <= 100:
        return f"Q{q} {fe.year}"
    if 170 <= n <= 195:
        return f"6M to {e}"
    if 260 <= n <= 285:
        return f"9M to {e}"
    return f"{d(start)}..{e}"


def cik_of(ex):
    return str(ex.get("meta", {}).get("group", "")).zfill(10)


def facts_of(ex):
    f = ex.get("target", {}).get("facts", [])
    return f if isinstance(f, list) else []


def fy_by_dates(ex):
    ends = [f.get("period_end") for f in facts_of(ex) if f.get("period_end")]
    return fiscal_end(max(ends)).year if ends else None


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else None


def compact(target):
    return json.dumps(target, separators=(",", ":"), ensure_ascii=False)


# ----------------------------------------------------------------------------------------------- 1 splits
def check_splits(data, rep, cutoff, companies=None):
    S = "1 splits"
    for s, exs in data.items():
        cos = {cik_of(e) for e in exs}
        accs = {e.get("meta", {}).get("filing", {}).get("accession") for e in exs}
        rep.add(S, f"{s}: {len(exs)} examples, {len(cos)} companies, {len(accs)} filings, "
                   f"{sum(len(facts_of(e)) for e in exs)} facts", "INFO")
    wrong_split = [e["id"] for s, exs in data.items() for e in exs if e.get("meta", {}).get("split") != s]
    rep.add(S, "meta.split equals the file it is in", status(wrong_split), f"{len(wrong_split)} examples", wrong_split)

    csplit = defaultdict(set)
    for s, exs in data.items():
        for e in exs:
            csplit[cik_of(e)].add(COMPANY_SPLIT[s])
    multi = [f"{c}: {sorted(v)}" for c, v in csplit.items() if len(v) > 1]
    rep.add(S, "no CIK in more than one company split (train / val / test)", status(multi), f"{len(multi)} CIKs", multi)
    n_by = Counter(next(iter(v)) for v in csplit.values() if len(v) == 1)
    rep.add(S, f"companies per company split: {dict(n_by)}", "INFO")

    if companies:
        mism = [f"{c}: data {sorted(v)} vs companies.csv {companies.get(c)}" for c, v in csplit.items()
                if companies.get(c) is not None and companies[c] not in v]
        unknown = [c for c in csplit if c not in companies]
        rep.add(S, "company split agrees with companies.csv", status(mism or unknown),
                f"{len(mism)} disagree, {len(unknown)} not in companies.csv", mism + unknown)
        empty = Counter(v for c, v in companies.items() if c not in csplit)
        rep.add(S, f"companies.csv: {dict(Counter(companies.values()))}; with no examples: {dict(empty)}", "INFO")
    else:
        rep.add(S, "company split agrees with companies.csv", "SKIP", "no companies.csv (use --companies)")

    bad_time, disagree = [], []
    for s, exs in data.items():
        for e in exs:
            fy_meta, fy_dates = e.get("meta", {}).get("fy"), fy_by_dates(e)
            for name, fy in (("meta.fy", fy_meta), ("latest period_end", fy_dates)):
                if fy is None:
                    continue
                if (fy > cutoff) != POST_CUTOFF[s]:
                    bad_time.append(f"{e['id']} in {s}: {name} year {fy}")
            if fy_meta is not None and fy_dates is not None and fy_meta != fy_dates:
                disagree.append(f"{e['id']}: meta.fy {fy_meta}, latest period_end year {fy_dates}")
    rep.add(S, f"train/val end at FY{cutoff}; both test slices are after it (meta.fy and target dates)",
            status(bad_time), f"{len(bad_time)} violations", bad_time)
    rep.add(S, "meta.fy agrees with the fiscal year of the latest period_end", status(disagree, warn=True),
            f"{len(disagree)} examples", disagree)

    post_train = [f"{e['id']} in {s}" for s, exs in data.items() for e in exs
                  if COMPANY_SPLIT[s] == "train" and (fy_by_dates(e) or 0) > cutoff and s != "test_known_company"]
    rep.add(S, "post-cutoff filings of train companies only in test_known_company", status(post_train),
            f"{len(post_train)} examples", post_train)

    acc_split = defaultdict(set)
    for s, exs in data.items():
        for e in exs:
            acc_split[e.get("meta", {}).get("filing", {}).get("accession")].add(s)
    multi_acc = [f"{a}: {sorted(v)}" for a, v in acc_split.items() if len(v) > 1]
    rep.add(S, "no filing in more than one split", status(multi_acc), f"{len(multi_acc)} filings", multi_acc)
    ids = Counter(e.get("id") for exs in data.values() for e in exs)
    dup = [i for i, n in ids.items() if n > 1]
    rep.add(S, "example ids unique", status(dup), f"{len(dup)} duplicated", dup)
    for s in ("train", "val"):
        if s in data and data[s]:
            ends = [f["period_end"] for e in data[s] for f in facts_of(e) if f.get("period_end")]
            filed = [e["meta"]["filing"]["filed_date"] for e in data[s] if e.get("meta", {}).get("filing")]
            rep.add(S, f"{s}: latest period_end {max(ends, default=None)}, latest filed_date {max(filed, default=None)}", "INFO")


# ----------------------------------------------------------------------------------------------- 2 leakage
def check_leakage(data, rep):
    S = "2 leakage"
    for name, pat in LEAK_PATTERNS.items():
        rx = re.compile(pat, re.I)
        hits = []
        for exs in data.values():
            for e in exs:
                for where, text in [("prompt", excerpt(e.get("prompt", "")))] + \
                                   [("span", f.get("source_span", "")) for f in facts_of(e)]:
                    m = rx.search(text or "")
                    if m:
                        a = max(0, m.start() - 30)
                        hits.append(f"{e['id']} ({where}): ...{text[a:m.end() + 30]!r}...")
                        break
        rep.add(S, f"no {name} in prompts or spans", status(hits), f"{len(hits)} examples", hits)


# ----------------------------------------------------------------------------------------------- 3 contract
def check_contract(data, rep):
    S = "3 contract"
    B = defaultdict(list)
    labels = defaultdict(set)              # (cik, label, instant?) -> periods
    jan = []
    concept_count = Counter()
    for _split, exs in data.items():
        for e in exs:
            tgt = e.get("target", {})
            meta = e.get("meta", {})
            filing = meta.get("filing", {}) or {}
            form = filing.get("form", "10-K")
            if set(tgt) != {"facts"}:
                B["target is only {facts} (no generated filing block)"].append(f"{e['id']}: {sorted(tgt)}")
            if set(filing) != FILING_KEYS:
                B["meta.filing has exactly form / filed_date / accession"].append(f"{e['id']}: {sorted(filing)}")
            else:
                if form not in {"10-K", "10-Q"}:
                    B["meta.filing.form is 10-K or 10-Q"].append(f"{e['id']}: {form}")
                if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", str(filing["accession"])):
                    B["meta.filing.accession format"].append(f"{e['id']}: {filing['accession']}")
                try:
                    d(filing["filed_date"])
                except ValueError:
                    B["meta.filing.filed_date is a date"].append(f"{e['id']}: {filing['filed_date']}")
            if not facts_of(e):
                B["target has at least one fact"].append(e["id"])
            # the fiscal-year line (EDGAR metadata, outside the excerpt) must give the target's own dates
            head = e.get("prompt", "").split("Excerpt:\n", 1)[0]
            m = re.search(r"Fiscal year of this filing(?:: (\d{4}-\d\d-\d\d) to| ends) (\d{4}-\d\d-\d\d)\.", head)
            if not m:
                B["prompt has the fiscal-year line"].append(e["id"])
            elif facts_of(e):
                latest = max(str(f.get("period_end")) for f in facts_of(e))
                starts = {f.get("period_start") for f in facts_of(e) if f.get("period_end") == latest and f.get("period_start")}
                if latest != m.group(2) or (starts and starts != {m.group(1)}):
                    B["fiscal-year line matches the latest target period"].append(
                        f"{e['id']}: line {m.group(1)}..{m.group(2)}, target {sorted(starts)}..{latest}")
            money, share_scale = expected_scales(e.get("prompt", ""))
            for f in facts_of(e):
                fid = f"{e['id']} {f.get('concept')} {f.get('period_end')}"
                if set(f) != FACT_KEYS:
                    B["fact keys are exactly the contract's"].append(f"{fid}: extra {sorted(set(f) - FACT_KEYS)}, missing {sorted(FACT_KEYS - set(f))}")
                    if not FACT_KEYS <= set(f):
                        continue
                c = f["concept"]
                concept_count[c] += 1
                if c in REVENUE_TAGS[1:]:
                    B["revenue tags mapped to the canonical Revenues"].append(fid)
                    c = "Revenues"                     # check the rest as the canonical concept
                elif c not in CONCEPTS:
                    B["concept is one of the 22"].append(fid)
                    continue
                v = f["value"]
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    B["value is a finite number (not a string)"].append(f"{fid}: {v!r}")
                    continue
                nums = span_numbers(f["source_span"])
                if not any(n == v for n, _ in nums):
                    if any(abs(n) == abs(v) for n, _ in nums):
                        B["value keeps the printed sign (parentheses -> minus)"].append(f"{fid}: value {v}, span {f['source_span']!r}")
                    # value not printed at all: reported under grounding
                if f["scale"] not in (1, 1_000, 1_000_000, 1_000_000_000):
                    B["scale is 1 / 1e3 / 1e6 / 1e9"].append(f"{fid}: {f['scale']}")
                elif c in PER_SHARE:
                    if f["scale"] != 1:
                        B["per-share scale is 1"].append(f"{fid}: {f['scale']}")
                else:
                    # share counts: the stated share scale, else the money scale, or printed in full
                    want = {share_scale or money or 1, money or 1, 1} if c in SHARES else {money or 1}
                    if f["scale"] not in want:
                        B["scale matches the excerpt's scale line"].append(f"{fid}: scale {f['scale']}, scale line says {sorted(want)}")
                if f["unit"] != UNIT[c]:
                    B["unit (USD, USD/shares, shares)"].append(f"{fid}: {f['unit']}, expected {UNIT[c]}")
                try:
                    end = d(f["period_end"])
                    start = None if f["period_start"] is None else d(f["period_start"])
                except (TypeError, ValueError):
                    B["period dates are ISO dates"].append(f"{fid}: {f['period_start']!r} {f['period_end']!r}")
                    continue
                if c in INSTANT and start is not None:
                    B["period_start null for balance-sheet facts"].append(f"{fid}: start {start}")
                if c not in INSTANT and start is None:
                    B["flow facts have a period_start"].append(fid)
                if start is not None and start >= end:
                    B["period_start before period_end"].append(f"{fid}: {start} .. {end}")
                if filing.get("filed_date") and end > d(filing["filed_date"]):
                    B["period_end not after the filing date"].append(f"{fid}: ends {end}, filed {filing['filed_date']}")
                want_label = period_label(start, end, form)
                if f["period_label"] != want_label:
                    B["period_label derived from the dates"].append(f"{fid}: {f['period_label']!r}, dates give {want_label!r}")
                labels[(cik_of(e), f["period_label"], start is None)].add((str(start), str(end)))
                if end.month == 1 and end.day <= 7:
                    jan.append(f"{fid}: ends {end}, labelled {f['period_label']}")
    for name in ["target is only {facts} (no generated filing block)", "meta.filing has exactly form / filed_date / accession",
                 "meta.filing.form is 10-K or 10-Q", "meta.filing.accession format", "meta.filing.filed_date is a date",
                 "target has at least one fact", "prompt has the fiscal-year line",
                 "fiscal-year line matches the latest target period", "fact keys are exactly the contract's", "concept is one of the 22",
                 "revenue tags mapped to the canonical Revenues", "value is a finite number (not a string)",
                 "value keeps the printed sign (parentheses -> minus)", "scale is 1 / 1e3 / 1e6 / 1e9", "per-share scale is 1",
                 "scale matches the excerpt's scale line", "unit (USD, USD/shares, shares)", "period dates are ISO dates",
                 "period_start null for balance-sheet facts", "flow facts have a period_start", "period_start before period_end",
                 "period_end not after the filing date", "period_label derived from the dates"]:
        rep.add(S, name, status(B[name]), f"{len(B[name])}", B[name])
    clash, near = [], []
    for k, v in labels.items():
        if len(v) > 1:
            ends = sorted(d(e) for _, e in v)
            (clash if (ends[-1] - ends[0]).days > 7 else near).append(f"CIK {k[0]} label {k[1]!r}: {sorted(v)}")
    rep.add(S, "one period per label within a company (52/53-week years can give two periods one label)",
            status(clash), f"{len(clash)} labels", clash)
    rep.add(S, "one period tagged with end dates a few days apart in different filings (filer XBRL)",
            "INFO" if not near else "WARN", f"{len(near)} labels", near)
    rep.add(S, "periods ending Jan 1-7 (counted in the previous fiscal year)", "INFO",
            f"{len(jan)} facts", jan)
    missing = [c for c in CONCEPTS if concept_count[c] == 0]
    rep.add(S, f"facts per concept: {dict(sorted(concept_count.items(), key=lambda x: -x[1]))}",
            "WARN" if missing else "INFO", f"no examples for: {missing}" if missing else "")


# ----------------------------------------------------------------------------------------------- 4 grounding
def load_xbrl(path, ciks=()):
    """-> {(cik10, concept, start|'', end, accession): [(value, tag)]}. Accepts
      - the fundamentals table (csv / csv.gz): ONE preferred tag per concept, so a printed "Net sales" can differ from
        its "Revenues" when a company tags both (use it to see what the pipeline will compare against);
      - a folder of companyfacts CIK##########.json files, or the builder's SEC download cache (data/cache/sec, files
        named by the SHA-1 of the URL; needs `ciks`): every contract and alias tag."""
    import hashlib
    idx = defaultdict(list)
    p = Path(path)
    if p.is_dir():
        files = [(re.sub(r"\D", "", fp.stem).zfill(10), fp) for fp in sorted(p.glob("CIK*.json"))]
        if not files:
            for cik in sorted(set(ciks)):
                url = f"https://data.sec.gov/api/xbrl/companyfacts/CIK{str(cik).zfill(10)}.json"
                fp = p / hashlib.sha1(url.encode()).hexdigest()
                if fp.exists():
                    files.append((str(cik).zfill(10), fp))
        for cik, fp in files:
            gaap = json.loads(fp.read_text(encoding="utf-8")).get("facts", {}).get("us-gaap", {})
            for c in CONCEPTS:
                tags = (REVENUE_TAGS if c == "Revenues" else [c]) + ALIAS_TAGS.get(c, [])
                for tag in tags:
                    for row in gaap.get(tag, {}).get("units", {}).get(UNIT[c], []):
                        idx[(cik, c, row.get("start") or "", row["end"], row["accn"])].append((float(row["val"]), tag))
    else:
        import pandas as pd
        t = pd.read_csv(p, dtype={"cik": str, "accession": str, "period_start": str, "period_end": str, "tag": str})
        tag = t["tag"] if "tag" in t else t["concept"]
        for cik, c, s, e, a, v, g in zip(t["cik"], t["concept"], t["period_start"], t["period_end"], t["accession"], t["value"], tag):
            idx[(str(cik).zfill(10), c, "" if (s is None or s != s) else str(s)[:10], str(e)[:10], a)].append((float(v), g))
    return idx


def check_grounding(data, rep, xbrl=None):
    S = "4 grounding"
    not_in, no_number, n = [], [], 0
    for exs in data.values():
        for e in exs:
            prompt = e.get("prompt", "")
            lines = set(excerpt(prompt).split("\n"))
            for f in facts_of(e):
                n += 1
                fid = f"{e['id']} {f.get('concept')} {f.get('period_end')}"
                span = f.get("source_span", "")
                if not span or span not in prompt:
                    not_in.append(f"{fid}: {span!r}")
                elif span not in lines:
                    not_in.append(f"{fid}: a substring of the excerpt but not a whole row: {span!r}")
                v = f.get("value")
                if not any(isinstance(v, (int, float)) and abs(m) == abs(v) for m, _ in span_numbers(span)):
                    no_number.append(f"{fid}: value {v!r} not printed in {span!r}")
    rep.add(S, "every source_span is a whole row of its chunk, verbatim", status(not_in), f"{len(not_in)} of {n} facts", not_in)
    rep.add(S, "every source_span contains the printed number", status(no_number), f"{len(no_number)} of {n} facts", no_number)
    if xbrl is None:
        rep.add(S, "values match XBRL (|value x scale - XBRL| <= 0.5 x scale)", "SKIP", "no --xbrl given")
        return
    NCI = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    # per filing: total equity incl. NCI stands in for StockholdersEquity only where the filing does not tag the latter
    main_equity = {(k[0], k[4]) for k, rows in xbrl.items() if k[1] == "StockholdersEquity" and any(t == "StockholdersEquity" for _, t in rows)}
    cnt, ex = Counter(), defaultdict(list)
    K_MATCH, K_MIS, K_NONE = "match", "mismatch", "no XBRL fact for this concept, period and accession"
    K_SIGN = "printed sign differs from XBRL's (e.g. capex printed in parentheses, stored positive)"
    K_LOOSE = "mismatches that would pass the old 0.5 x scale tolerance"
    K_ALIAS = "matched only through an accepted alias tag (CostOfGoodsSold, EarningsPerShareBasicAndDiluted, ...)"
    K_NCI = "equity matched through the total-equity-incl.-NCI tag although the filing tags StockholdersEquity"
    for exs in data.values():
        for e in exs:
            acc = e.get("meta", {}).get("filing", {}).get("accession")
            for f in facts_of(e):
                if not isinstance(f.get("value"), (int, float)) or not isinstance(f.get("scale"), (int, float)):
                    continue
                fid = f"{e['id']} {f['concept']} {f.get('period_start')}..{f['period_end']}"
                key = (cik_of(e), f["concept"], f.get("period_start") or "", f["period_end"], acc)
                rows = xbrl.get(key, [])
                if not rows:
                    cnt[K_NONE] += 1
                    ex[K_NONE].append(fid)
                    continue
                v, s = float(f["value"]), float(f["scale"])
                # printed decimals from the span cell that carries the value (else from the value itself)
                decs = [dc for n, dc in span_numbers(f.get("source_span", "")) if abs(abs(n) - abs(v)) < 1e-9]
                dec = decs[0] if decs else (len(repr(abs(v)).split(".")[1].rstrip("0")) if "." in repr(float(v)) else 0)
                tol = 0.5 * s * 10 ** (-dec)
                hit = [(x, t) for x, t in rows if abs(abs(v) * s - abs(x)) <= tol + 1e-9]       # rule decided 2026-10-30
                if not hit:
                    cnt[K_MIS] += 1
                    ex[K_MIS].append(f"{fid}: {v} x {s:g} = {v * s:,.2f}, XBRL {[x for x, _ in rows]}")
                    if any(abs(abs(v) * s - abs(x)) <= 0.5 * s + 1e-9 for x, _ in rows):
                        cnt[K_LOOSE] += 1
                        ex[K_LOOSE].append(fid)
                    continue
                cnt[K_MATCH] += 1
                if all((v < 0) != (x < 0) for x, _ in hit if x != 0) and v != 0:
                    cnt[K_SIGN] += 1
                    ex[K_SIGN].append(f"{fid}: printed {v}, XBRL {[x for x, _ in hit]}")
                tags = {t for _, t in hit}
                if not tags & set(REVENUE_TAGS + [f["concept"]]):
                    if tags == {NCI} and (key[0], key[4]) in main_equity:
                        cnt[K_NCI] += 1
                        ex[K_NCI].append(fid)
                    else:
                        cnt[K_ALIAS] += 1
                        ex[K_ALIAS].append(f"{fid}: {sorted(tags)}")
    # recall of the labels: a statement concept that XBRL reports for the chunk's period and whose value is printed in
    # the chunk, but is not in the target, teaches the model to leave visible facts out
    STATEMENT = {"income": set(INCOME) - {"NetIncomeLoss", "IncomeTaxExpenseBenefit"},
                 "balance": set(BALANCE) - {"CashAndCashEquivalentsAtCarryingValue"},
                 "cashflow": set(CASHFLOW)}
    by_period = defaultdict(list)
    for (cik, c, _start, en, a), rows in xbrl.items():
        if c == "StockholdersEquity" and (cik, a) in main_equity:
            rows = [(v, t) for v, t in rows if t != NCI]
        if rows:
            by_period[(cik, a, en)].append((c, [v for v, _ in rows]))
    seen, missed, mex = Counter(), Counter(), defaultdict(list)
    for exs in data.values():
        for e in exs:
            facts = facts_of(e)
            kind = e.get("meta", {}).get("kind")
            if not facts or kind not in STATEMENT:
                continue
            acc = e.get("meta", {}).get("filing", {}).get("accession")
            end = max(f["period_end"] for f in facts)
            lab = {f["concept"] for f in facts}
            cells = [printed_number(c) for line in excerpt(e.get("prompt", "")).split("\n") for c in line.split(" | ")[1:]]
            cells = [x for x in cells if x and abs(x[0]) >= 100]          # at least 3 digits: no coincidences on tiny numbers
            for c, vals in by_period.get((cik_of(e), acc, end), []):
                if c not in STATEMENT[kind]:
                    continue
                seen[c] += 1
                if c in lab:
                    continue
                if any(abs(abs(n) * sc - abs(v)) <= 0.5 * sc * 10 ** (-dec) for n, dec in cells for sc in (1, 1e3, 1e6, 1e9) for v in vals):
                    missed[c] += 1
                    mex[c].append(f"{e['id']} {c}")
    n_seen, n_miss = sum(seen.values()), sum(missed.values())
    per = ", ".join(f"{c} {missed[c]}/{seen[c]}" for c in sorted(missed, key=lambda c: -missed[c] / seen[c])[:8])
    rep.add(S, "label recall: statement concepts printed in the chunk (XBRL value found) but missing from the target",
            "WARN" if n_miss else "PASS", f"{n_miss} of {n_seen} ({n_miss / max(1, n_seen):.1%}); worst: {per}",
            [x for c in sorted(mex, key=lambda c: -missed[c]) for x in mex[c][:2]])
    total = cnt[K_MATCH] + cnt[K_MIS] + cnt[K_NONE]
    rep.add(S, "values match XBRL: |abs(value) x scale - abs(XBRL)| <= 0.5 x scale x 10^-printed decimals", status(cnt[K_MIS]),
            f"{cnt[K_MATCH]} match, {cnt[K_MIS]} mismatch, of {total}", ex[K_MIS])
    rep.add(S, K_LOOSE, "INFO", f"{cnt[K_LOOSE]}", ex[K_LOOSE])
    rep.add(S, K_NCI, status(cnt[K_NCI]), f"{cnt[K_NCI]}", ex[K_NCI])
    rep.add(S, K_NONE + " (unverified)", status(cnt[K_NONE], warn=True), f"{cnt[K_NONE]}", ex[K_NONE])
    rep.add(S, K_SIGN, "INFO", f"{cnt[K_SIGN]}", ex[K_SIGN])
    rep.add(S, K_ALIAS, "INFO", f"{cnt[K_ALIAS]}", ex[K_ALIAS])


# ----------------------------------------------------------------------------------------------- 5 duplicates
def check_duplicates(data, rep):
    S = "5 duplicates"
    dup_ex, dup_label, conflict, stale, comps = [], [], [], [], []
    by_filing = defaultdict(lambda: defaultdict(set))
    target_filings = defaultdict(set)
    shared = Counter()
    for s, exs in data.items():
        for e in exs:
            fl = e.get("meta", {}).get("filing", {}) or {}
            acc = fl.get("accession")
            keys, lab = Counter(), defaultdict(set)
            ends = [f["period_end"] for f in facts_of(e) if f.get("period_end")]
            latest = max(ends) if ends else None
            for f in facts_of(e):
                k = (f.get("concept"), f.get("period_start"), f.get("period_end"))
                keys[k] += 1
                lab[(f.get("concept"), f.get("period_label"))].add(k)
                try:
                    v, sc = float(f.get("value")), float(f.get("scale"))
                    dec = len(repr(abs(v)).split(".")[1].rstrip("0")) if "." in repr(v) else 0
                    by_filing[acc][k].add((round(v * sc, 6), 0.5 * sc * 10 ** (-dec)))    # amount, printed precision
                except (TypeError, ValueError):
                    by_filing[acc][k].add((str(f.get("value")), 0))
                target_filings[(cik_of(e),) + k].add((s, acc))
                if latest and f.get("period_end") != latest:
                    comps.append(f"{e['id']} {f.get('concept')} {f.get('period_end')} (latest {latest})")
            dup_ex += [f"{e['id']}: {k} x{n}" for k, n in keys.items() if n > 1]
            dup_label += [f"{e['id']}: {k[0]} {k[1]!r} -> {sorted(map(str, v))}" for k, v in lab.items() if len(v) > 1]
            if latest and fl.get("filed_date"):
                lag = (d(fl["filed_date"]) - d(latest)).days
                if lag > 120:
                    stale.append(f"{e['id']}: latest period ends {latest}, filed {fl['filed_date']} ({lag} days later)")
    sign_only = []
    for acc, ks in by_filing.items():
        for k, v in ks.items():
            if len(v) > 1:
                v = sorted(v, key=str)
                if any(isinstance(a, str) for a, _ in v):
                    conflict.append(f"{acc} {k}: amounts {[a for a, _ in v]}")
                    continue
                same = all(abs(a - b) <= max(ta, tb) + 1e-6 for a, ta in v for b, tb in v)
                same_mag = all(abs(abs(a) - abs(b)) <= max(ta, tb) + 1e-6 for a, ta in v for b, tb in v)
                if same:
                    continue                      # e.g. -6,382 in thousands and -6,382,433 in dollars
                (sign_only if same_mag else conflict).append(f"{acc} {k}: amounts {[a for a, _ in v]}")
        shared["facts repeated across chunks of one filing (same value)"] += sum(1 for v in ks.values() if len(v) == 1)
    rep.add(S, "no repeated (concept, period_start, period_end) within an example", status(dup_ex), f"{len(dup_ex)}", dup_ex)
    rep.add(S, "no two periods under one (concept, period_label) within an example", status(dup_label), f"{len(dup_label)}", dup_label)
    rep.add(S, "one amount per (concept, period) within a filing (value x scale)", status(conflict), f"{len(conflict)}", conflict)
    rep.add(S, "same amount printed with opposite signs in two statements of a filing (as printed)", "INFO",
            f"{len(sign_only)}", sign_only)
    multi = {k: v for k, v in target_filings.items() if len(v) > 1}
    fmt = lambda k, v: f"CIK {k[0]} {k[1]} {k[2]}..{k[3]}: {sorted(v)}"
    cross = [fmt(k, v) for k, v in multi.items() if len({s for s, _ in v}) > 1]
    multi = [fmt(k, v) for k, v in multi.items()]
    rep.add(S, "a (company, concept, period) is a target in one filing only (comparatives not repeated)",
            status(multi, warn=True), f"{len(multi)} periods in several filings, {len(cross)} of them across splits", cross or multi)
    rep.add(S, "targets are the filing's latest period only (finalize default)", "INFO" if not comps else "WARN",
            f"{len(comps)} comparative facts in targets", comps)
    rep.add(S, "latest target period ends <= 120 days before filing (10-K deadline is 60-90 days)",
            status(stale, warn=True), f"{len(stale)} examples", stale)


# ----------------------------------------------------------------------------------------------- 6 lengths
def check_lengths(data, rep, max_len, tokenizer=None):
    S = "6 lengths"
    allp, allt, alls = [], [], []
    for s, exs in data.items():
        p = [len(e.get("prompt", "")) for e in exs]
        t = [len(compact(e.get("target", {}))) for e in exs]
        tot = [a + b for a, b in zip(p, t)]
        allp += p; allt += t; alls += tot
        if exs:
            rep.add(S, f"{s} chars: prompt p50/p95/max {pct(p, .5)}/{pct(p, .95)}/{max(p)}; target {pct(t, .5)}/{pct(t, .95)}/{max(t)}; "
                       f"prompt+target {pct(tot, .5)}/{pct(tot, .95)}/{max(tot)}", "INFO")

    def est(text):              # Qwen splits numbers into single digits; ~3.5 characters per token otherwise
        dg = sum(ch.isdigit() for ch in text)
        return dg + int((len(text) - dg) / 3.5) + 1
    ests = [est(e.get("prompt", "")) + est(compact(e.get("target", {}))) + 20 for exs in data.values() for e in exs]
    over = sum(x > max_len for x in ests)
    rep.add(S, f"estimated tokens (digits + other/3.5) p50/p95/max {pct(ests, .5)}/{pct(ests, .95)}/{max(ests, default=0)}; "
               f"over {max_len}: {over}", "INFO" if not over else "WARN", "estimate only; run --tokenizer on Kaggle")
    if not tokenizer:
        rep.add(S, f"token counts (chat template, prompt + target) <= max_seq_length {max_len}", "SKIP", "no --tokenizer given")
        return
    if isinstance(tokenizer, str):
        from transformers import AutoTokenizer
        tok, name = AutoTokenizer.from_pretrained(tokenizer), tokenizer
    else:                                   # an already loaded tokenizer (tests, notebooks)
        tok, name = tokenizer, type(tokenizer).__name__
    sizes, over_ex = {}, []
    for s, exs in data.items():
        n = []
        for e in exs:
            msgs = [{"role": "user", "content": e.get("prompt", "")}, {"role": "assistant", "content": compact(e.get("target", {}))}]
            text = tok.apply_chat_template(msgs, tokenize=False)      # the exact training string, special tokens included
            k = len(tok(text, add_special_tokens=False)["input_ids"])
            n.append(k)
            if k > max_len:
                over_ex.append(f"{e['id']}: {k} tokens")
        sizes[s] = n
        if n:
            rep.add(S, f"{s} tokens p50/p95/max {pct(n, .5)}/{pct(n, .95)}/{max(n)}", "INFO")
    alln = [x for v in sizes.values() for x in v]
    rep.add(S, f"token counts (chat template, prompt + target) <= max_seq_length {max_len}", status(over_ex),
            f"{len(over_ex)} of {len(alln)} over; p50/p95/max {pct(alln, .5)}/{pct(alln, .95)}/{max(alln, default=0)} ({name})", over_ex)


# ----------------------------------------------------------------------------------------------- main
def load_companies(path):
    import csv
    with open(path, encoding="utf-8") as f:
        return {str(r["cik"]).zfill(10): r["split"] for r in csv.DictReader(f)}


def run(data, cutoff=2023, companies=None, xbrl=None, max_len=4096, tokenizer=None, n_examples=3):
    rep = Report(n_examples)
    check_splits(data, rep, cutoff, companies)
    check_leakage(data, rep)
    check_contract(data, rep)
    check_grounding(data, rep, xbrl)
    check_duplicates(data, rep)
    check_lengths(data, rep, max_len, tokenizer)
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data", default="data/extractor", help="folder with <split><suffix>.jsonl")
    ap.add_argument("--suffix", default="_final", help="_final (default), _clean or '' for the raw build")
    ap.add_argument("--companies", help="companies.csv (default: <data>/companies.csv if present)")
    ap.add_argument("--xbrl", help="fundamentals_xbrl.csv(.gz), a folder of companyfacts CIK##########.json, or data/cache/sec")
    ap.add_argument("--cutoff-fy", type=int, default=2023)
    ap.add_argument("--tokenizer", help="e.g. Qwen/Qwen3-4B-Instruct-2507 (needs transformers + the HF Hub)")
    ap.add_argument("--max-seq-length", type=int, default=4096)
    ap.add_argument("--examples", type=int, default=3, help="failing examples printed per check")
    ap.add_argument("--json-out", help="write the full report (all failing examples) as JSON")
    a = ap.parse_args(argv)
    data = load_examples(a.data, a.suffix)
    cpath = a.companies or (Path(a.data) / "companies.csv")
    companies = load_companies(cpath) if Path(cpath).exists() else None
    xbrl = load_xbrl(a.xbrl, {cik_of(e) for exs in data.values() for e in exs}) if a.xbrl else None
    rep = run(data, a.cutoff_fy, companies, xbrl, a.max_seq_length, a.tokenizer, a.examples)
    rep.print()
    if a.json_out:
        rows = [dict(r, n_examples=len(r["examples"]), examples=r["examples"][:200]) for r in rep.rows]
        Path(a.json_out).write_text(json.dumps(rows, indent=1, default=str), encoding="utf-8")
    return 1 if rep.failed() else 0


if __name__ == "__main__":
    sys.exit(main())
