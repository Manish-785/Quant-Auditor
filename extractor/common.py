"""Shared constants and a polite, cached SEC client.

Set SEC_USER_AGENT="Your Name your.email@example.com" before running anything
that touches sec.gov (SEC blocks requests without a contact User-Agent).
"""
import hashlib
import json
import os
import pathlib
import threading
import time

import pandas as pd
import requests

DATA = pathlib.Path(os.environ.get("QA_DATA", "data"))
FORMS = {"10-K", "10-Q"}                      # 10-K/A etc. excluded on purpose
FINANCIAL_SIC = range(6000, 6800)             # SIC 6000-6799 = finance, insurance, real estate
FY_START, FY_END = 2011, 2025
CUTOFF_FY = 2023                              # "Y" in the design notes section 7
SPLIT_COUNTS = {"train": 200, "val": 25, "test": 25}
SEED = 3407
N_COMPANIES = sum(SPLIT_COUNTS.values())

CONCEPTS = [
    # income
    "Revenues", "CostOfRevenue", "GrossProfit", "ResearchAndDevelopmentExpense",
    "SellingGeneralAndAdministrativeExpense", "OperatingIncomeLoss", "IncomeTaxExpenseBenefit",
    "NetIncomeLoss", "EarningsPerShareBasic", "EarningsPerShareDiluted",
    "WeightedAverageNumberOfDilutedSharesOutstanding",
    # balance sheet
    "Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
    "LiabilitiesAndStockholdersEquity", "CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent",
    # cash flow
    "NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInInvestingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment",
]
assert len(CONCEPTS) == 22

# Revenue is tagged three ways; all map to the canonical concept "Revenues" (preference order).
REVENUE_TAGS = ["RevenueFromContractWithCustomerExcludingAssessedTax", "Revenues", "SalesRevenueNet"]
# concept -> XBRL tags that carry it, in preference order (canonical tag first unless noted).
# Added after the pilot: these were visible in filings but unlabelled.
TAGS_FOR = {c: [c] for c in CONCEPTS}
TAGS_FOR["Revenues"] = REVENUE_TAGS
TAGS_FOR["CostOfRevenue"] = ["CostOfRevenue", "CostOfGoodsAndServicesSold", "CostOfGoodsSold"]
TAGS_FOR["StockholdersEquity"] = ["StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"]
# Tags that measure a DIFFERENT quantity than the concept (total equity vs parent equity). In the fundamentals table
# they are used only if the company never reports the main tag, so a company's series never mixes the two.
DIFFERENT_QUANTITY_TAGS = {"StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"}
TAGS_FOR["EarningsPerShareBasic"] = ["EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted"]
TAGS_FOR["EarningsPerShareDiluted"] = ["EarningsPerShareDiluted", "EarningsPerShareBasicAndDiluted"]
UNIT_OF = {"EarningsPerShareBasic": "USD/shares", "EarningsPerShareDiluted": "USD/shares",
           "WeightedAverageNumberOfDilutedSharesOutstanding": "shares"}
PER_SHARE = {"EarningsPerShareBasic", "EarningsPerShareDiluted"}
# Balance-sheet (point-in-time) concepts: no period_start. Every other concept is a flow over a period.
INSTANT_CONCEPTS = {"Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
                    "LiabilitiesAndStockholdersEquity", "CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent"}


def pad_cik(cik) -> str:
    return f"{int(cik):010d}"


class SEC:
    """Rate-limited (<= `rate` req/s), retrying, disk-cached GET client for sec.gov / data.sec.gov."""

    def __init__(self, cache_dir=None, rate=6.0):
        ua = os.environ.get("SEC_USER_AGENT", "")
        if "@" not in ua:
            raise RuntimeError('Set SEC_USER_AGENT="Your Name your.email@example.com" first.')
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.gap, self.last, self.lock, self.cool_until = 1.0 / rate, 0.0, threading.Lock(), 0.0
        self.cache = pathlib.Path(cache_dir or DATA / "cache" / "sec")
        self.cache.mkdir(parents=True, exist_ok=True)

    def get(self, url: str, cache: bool = True) -> bytes:
        path = self.cache / hashlib.sha1(url.encode()).hexdigest()
        if cache and path.exists():
            return path.read_bytes()
        last = None
        for attempt in range(8):
            with self.lock:                                   # reserve a time slot (also honours a shared cool-down)
                now = time.monotonic()
                wait = max(0.0, self.last + self.gap - now, self.cool_until - now)
                self.last = now + wait
            if wait:
                time.sleep(wait)
            try:
                r = self.s.get(url, timeout=60)
            except (requests.exceptions.ConnectionError, requests.exceptions.Timeout,
                    requests.exceptions.ChunkedEncodingError):
                last = "connection error"
                time.sleep(min(2 ** attempt, 30))
                continue
            if r.status_code == 200:
                if cache:
                    path.write_bytes(r.content)
                return r.content
            if r.status_code == 404:
                raise FileNotFoundError(url)
            if r.status_code in (403, 429, 500, 502, 503, 504):
                last = r.status_code
                if r.status_code in (403, 429):               # SEC rate-limit signal: ALL threads pause
                    with self.lock:
                        self.cool_until = max(self.cool_until, time.monotonic() + 30 * (attempt + 1))
                else:
                    time.sleep(2 ** attempt)
                continue
            r.raise_for_status()
        raise RuntimeError(f"giving up on {url} (last status: {last})")

    def json(self, url: str):
        return json.loads(self.get(url))


def list_filings(sec: SEC, cik) -> pd.DataFrame:
    """All filings of a company (recent + older submission files) with sic attached in .attrs."""
    base = "https://data.sec.gov/submissions/"
    sub = sec.json(f"{base}CIK{pad_cik(cik)}.json")
    parts = [pd.DataFrame(sub["filings"]["recent"])]
    for f in sub["filings"].get("files", []):
        parts.append(pd.DataFrame(sec.json(base + f["name"])))
    df = pd.concat(parts, ignore_index=True)
    df = df[["accessionNumber", "filingDate", "reportDate", "form", "primaryDocument"]]
    df.columns = ["accession", "filed_date", "report_date", "form", "primary_doc"]
    df.attrs["sic"] = int(sub["sic"]) if str(sub.get("sic", "")).isdigit() else None
    df.attrs["sic_desc"] = sub.get("sicDescription")
    return df


def filing_url(cik, accession: str, primary_doc: str) -> str:
    return f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}/{primary_doc}"


_TOK = {}
def make_token_counter():
    """Qwen3 tokenizer via the lightweight `tokenizers` package (no torch, so no OpenMP clash on Anaconda);
    else a conservative estimate for number-dense text."""
    if "fn" in _TOK:
        return _TOK["fn"], _TOK["name"]
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
        _TOK["fn"] = lambda t: len(tok.encode(t, add_special_tokens=False).ids)
        _TOK["name"] = "Qwen3 tokenizer"
    except Exception as e:
        print("WARNING: could not load the Qwen3 tokenizer, using an estimate:", repr(e)[:150])
        def _est(t):   # Qwen splits numbers into single digits, so digits ~1 token each; other text ~3.5 chars/token
            d = sum(c.isdigit() for c in t)
            return d + int((len(t) - d) / 3.5) + 1
        _TOK["fn"], _TOK["name"] = _est, "ESTIMATE (digits + other/3.5)"
    return _TOK["fn"], _TOK["name"]