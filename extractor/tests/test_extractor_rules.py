"""Rules decided 2026-10-30 (the design notes section 6 / 7): printed sign kept and magnitudes matched, tolerance at the
printed precision, total equity incl. NCI only as a company-level fallback, Jan 1-7 period ends in the previous year.

    python extractor/tests/test_extractor_rules.py      (or pytest)
"""
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import pandas as pd
from build_examples import split_of
from extractor_eval import score_example, supported
from filings import extract_statements
from labels import label_chunk
from xbrl import extract_facts, fiscal_end, fiscal_year, period_label

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from test_extractor import FACTS, HTML


def test_jan_1_to_7_period_ends_belong_to_the_previous_year():
    # a 52/53-week retailer: years ending 2023-01-01 and 2023-12-30 must not share a label
    assert period_label("2022-01-03", "2023-01-01", "10-K") == "FY2022"
    assert period_label("2023-01-02", "2023-12-30", "10-K") == "FY2023"
    assert period_label("2023-12-31", "2025-01-04", "10-K") == "FY2024"        # 53-week year
    assert period_label(None, "2023-01-01", "10-K") == "FY2022"                 # its balance sheet date too
    assert period_label("2022-10-02", "2023-01-01", "10-Q") == "Q4 2022"
    assert period_label(None, "2024-01-07", "10-Q") == "Q4 2023"
    # late-January / February fiscal year ends keep the year they end in (Walmart FY2024 ends 2024-01-31)
    assert period_label("2023-02-01", "2024-01-31", "10-K") == "FY2024"
    assert period_label(None, "2024-01-08", "10-K") == "FY2024"
    assert fiscal_end("2024-12-31") == pd.Timestamp("2024-12-31") and fiscal_year("2023-01-07") == 2022


def test_split_year_uses_the_same_rule():
    # build_examples.process: fy = fiscal_year(report_date); a year ending 2024-01-02 is FY2023 (train), not test
    assert split_of("train", fiscal_year("2024-01-02")) == "train"
    assert split_of("train", fiscal_year("2024-01-31")) == "test_known_company"
    assert split_of("test", fiscal_year("2024-01-06")) is None              # test companies before the cutoff: dropped


def test_nci_equity_row_not_labelled_when_parent_equity_exists():
    html = ("<p>(in millions)</p><table>" + "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td></tr>" for a, b, c in [
        ("", "December 31, 2023", "December 31, 2022"), ("Cash and cash equivalents", "50", "40"),
        ("Total current assets", "300", "280"), ("Total assets", "1,000", "900"), ("Total current liabilities", "200", "190"),
        ("Total liabilities", "700", "650"), ("Total stockholders' equity", "250", "200"),
        ("Total equity", "300", "250"), ("Total liabilities and equity", "1,000", "900")]) + "</table>")
    e = lambda tag, v, end="2023-12-31": {"end": end, "val": v, "accn": "A1", "form": "10-K", "filed": "2024-02-01"}
    cf = {"facts": {"us-gaap": {
        "StockholdersEquity": {"units": {"USD": [e("StockholdersEquity", 250e6)]}},
        "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": {"units": {"USD": [e("x", 300e6)]}},
        "Assets": {"units": {"USD": [e("Assets", 1000e6)]}}}}}
    facts = extract_facts(cf, keep_all_tags=True)
    bal = next(c for c in extract_statements(html) if c.kind == "balance")
    lab = label_chunk(bal, facts, "10-K", {})
    eq = [f for f in lab if f["concept"] == "StockholdersEquity"]
    assert [(f["value"], f["source_span"].split(" | ")[0]) for f in eq] == [(250, "Total stockholders' equity")]


def test_tolerance_is_the_printed_precision():
    ch = {c.kind: c for c in extract_statements(HTML)}
    off = FACTS.copy()
    off.loc[off.concept == "EarningsPerShareBasic", "val"] = 6.12        # printed 6.11: within 0.5 x scale, not printed precision
    assert not any(f["concept"] == "EarningsPerShareBasic" for f in label_chunk(ch["income"], off, "10-K", {}))


def test_printed_sign_kept_and_support_is_sign_aware():
    ch = {c.kind: c for c in extract_statements(HTML)}
    cf = label_chunk(ch["cashflow"], FACTS, "10-K", {})                  # XBRL stores +9447, printed (9,447)
    capex = next(f for f in cf if f["concept"] == "PaymentsToAcquirePropertyPlantAndEquipment")
    assert capex["value"] == -9447
    prompt = "x\n\nExcerpt:\n" + capex["source_span"]
    assert supported(capex, prompt) and not supported(dict(capex, value=9447), prompt)
    s = score_example(prompt, json.dumps({"facts": [dict(capex, value=9447)]}), [capex])
    assert s["value_ok"] == 0 and s["unsupported"] == 1                    # a flipped sign is wrong and unsupported



def _table(rows):
    return "<p>(in thousands)</p><table>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"


CASHFLOW_WITH_INCOME_WORDS = [
    ("", "2024", "2023"), ("Operating activities", "", ""), ("Net income", "1,292", "831"),
    ("Depreciation and amortization", "300", "280"), ("Deferred income taxes", "(25", ")", "(10", ")"),
    ("Deferred revenue", "40", "35"), ("Income taxes payable", "12", "9"), ("Accounts receivable", "(50", ")", "(20", ")"),
    ("Net cash provided by operating activities", "1,218", "1,113"), ("Investing activities", "", ""),
    ("Purchases of property, plant and equipment", "(1,500", ")", "(1,200", ")"),
    ("Net cash used in investing activities", "(1,500", ")", "(1,200", ")"), ("Financing activities", "", ""),
    ("Net cash provided by financing activities", "24", "50"),
    ("Net (decrease) increase in cash and cash equivalents", "(258", ")", "(37", ")")]


def test_cashflow_statement_with_income_words_is_found():
    import re

    from bs4 import BeautifulSoup
    from filings import KIND_PATTERNS, classify, extract_statements, table_rows
    # (1) the wider "net change in cash" pattern gives the extra point
    html = _table(CASHFLOW_WITH_INCOME_WORDS)
    assert classify(table_rows(BeautifulSoup(html, "lxml").find("table")))[0::3] == ("cashflow", 2)
    assert [c.kind for c in extract_statements(html)] == ["cashflow"]
    # (2) without that line the margin over "income" is 1; all three activity sections keep the statement anyway
    html = _table(CASHFLOW_WITH_INCOME_WORDS[:-1])
    kind, score, n_num, margin = classify(table_rows(BeautifulSoup(html, "lxml").find("table")))
    assert kind == "cashflow" and margin == 1
    assert [c.kind for c in extract_statements(html)] == ["cashflow"]
    rx = re.compile(KIND_PATTERNS["cashflow"][-1], re.I)
    for t in ["Net increase in cash", "Net (decrease) increase in cash, cash equivalents and restricted cash",
              "Net increase (decrease) in cash and cash equivalents", "Net change in cash", "(Decrease)/Increase for year",
              "(Decrease) Increase for year", "Net decrease in cash"]:
        assert rx.search(t), t
    assert not rx.search("Cash and cash equivalents at end of year")


def test_three_sections_without_enough_numbers_still_skipped():
    from filings import extract_statements
    small = [("", "2024", "2023"), ("Net cash provided by operating activities", "1,218", "1,113"),
             ("Net cash used in investing activities", "(1,500", ")", "(1,200", ")"),
             ("Net cash provided by financing activities", "24", "50"), ("Net income", "1,292", "831"),
             ("Revenues", "9,000", "8,000")]                           # an MD&A liquidity summary
    assert extract_statements(_table(small)) == []


def test_saved_results_reused_only_for_the_same_build_version():
    import tempfile

    import build_examples as B
    calls = []

    class FakeSEC:
        def get(self, url, cache=True):
            calls.append(url)
            return HTML.encode()

    co = {"cik": "0000320193", "split": "train"}
    filing = {"accession": "0000320193-23-000106", "report_date": "2023-09-30", "primary_doc": "a.htm",
              "form": "10-K", "filed_date": "2023-11-03"}
    shift = lambda x: None if x is None or pd.isna(x) else (pd.Timestamp(x) - pd.DateOffset(years=1)).strftime("%Y-%m-%d")
    facts = FACTS.assign(start=FACTS.start.map(shift), end=FACTS.end.map(shift), accn=filing["accession"])
    count = lambda t: len(t) // 3
    with tempfile.TemporaryDirectory() as d:
        work = pathlib.Path(d)
        r1 = B.process(FakeSEC(), co, filing, facts, count, work, "v1")
        assert r1["examples"] and r1["build_version"] == "v1" and len(calls) == 1
        B.process(FakeSEC(), co, filing, facts, count, work, "v1")
        assert len(calls) == 1                                       # same version: reused, no download
        r2 = B.process(FakeSEC(), co, filing, facts, count, work, "v2")
        assert len(calls) == 1 and r2["build_version"] == "v2"       # new code: relabelled from the stored chunks
        assert r2["source"] == "stored chunks" and r2["examples"] == r1["examples"]
        r3 = B.process(FakeSEC(), co, filing, facts, count, work, "v3", refetch=True)
        assert len(calls) == 2 and r3["source"] == "download"        # --refetch downloads again
        old_format = dict(r1, build_version="v0")
        del old_format["chunks"]                                     # results saved before chunks were stored
        (work / f"{co['cik']}_{filing['accession']}.json").write_text(json.dumps(old_format))
        r4 = B.process(FakeSEC(), co, filing, facts, count, work, "v4")
        assert len(calls) == 2 and r4["examples"] == r1["examples"]  # rebuilt from the examples' text, same labels
        (work / "0000000001_0000000001-20-000001.json").write_text(json.dumps(dict(r1, build_version="old")))
        out = pathlib.Path(d) / "out"
        out.mkdir()
        summary = B.merge(work, out, "v4")
        assert summary["ignored"] == {"ignored: other build version": 1}
        assert sum(summary["examples_per_split"].values()) == len(r4["examples"])
    assert B.build_version("x") == B.build_version("x") != B.build_version("y")



def _facts(rows, accn="A1"):
    return pd.DataFrame(rows, columns=["concept", "start", "end", "val"]).assign(accn=accn)


def _chunk(rows, kind="balance", scale_text="(in millions)"):
    from filings import extract_statements
    html = (f"<p>{scale_text}</p>" if scale_text else "") + _table([("", "December 31, 2023", "December 31, 2022")] + rows)
    return next(c for c in extract_statements(html.replace("(in thousands)", "")) if c.kind == kind)


BAL = [("Cash and cash equivalents", "500", "400"), ("Total current assets", "3,000", "2,800"),
       ("Property, plant and equipment, net", "9,000", "8,000"), ("Total assets", "12,000", "10,800"),
       ("Total current liabilities", "2,000", "1,900"), ("Long-term debt", "4,000", "3,500"),
       ("Total liabilities", "7,000", "6,500"), ("Total Acme Corp stockholders' deficit", "(2,969)", "4,300"),
       ("Noncontrolling interests", "7,969", "0"), ("Total liabilities and equity", "12,000", "10,800")]
END, PREV = "2023-12-31", "2022-12-31"
BAL_FACTS = [("CashAndCashEquivalentsAtCarryingValue", None, END, 500e6), ("AssetsCurrent", None, END, 3000e6),
             ("Assets", None, END, 12000e6), ("LiabilitiesCurrent", None, END, 2000e6), ("Liabilities", None, END, 7000e6),
             ("StockholdersEquity", None, END, -2969e6), ("StockholdersEquity", None, PREV, 4300e6),
             ("LiabilitiesAndStockholdersEquity", None, END, 12000e6), ("LongTermDebtNoncurrent", None, END, 4000e6)]


def test_value_pass_labels_company_specific_wordings():
    lab = label_chunk(_chunk(BAL), _facts(BAL_FACTS), "10-K", {})
    eq = {f["period_end"]: (f["value"], f["source_span"].split(" | ")[0]) for f in lab if f["concept"] == "StockholdersEquity"}
    assert eq == {END: (-2969, "Total Acme Corp stockholders' deficit"), PREV: (4300, "Total Acme Corp stockholders' deficit")}
    by = {(f["concept"], f["period_end"]): f["source_span"].split(" | ")[0] for f in lab}
    assert by[("Assets", END)] == "Total assets" and by[("LiabilitiesAndStockholdersEquity", END)] == "Total liabilities and equity"


def test_value_pass_needs_one_row_and_three_digits():
    from filings import extract_statements
    rows = [("Net revenues", "5,000", "4,000"), ("Cost of products", "3,000", "2,500"), ("Gross profit", "2,000", "1,500"),
            ("Engineering", "1,200", "1,000"), ("Product development", "1,200", "900"),   # 1,200 printed in two rows
            ("Income (loss) from operations", "700", "600"), ("Other income, net", "70", "5"),
            ("Income before income taxes", "770", "605"), ("Provision for income taxes", "170", "105"),
            ("Net income", "600", "500"), ("Net income per share, basic", "6.00", "5.00")]
    html = _table([("", "2023", "2022")] + rows).replace("(in thousands)", "(in millions)")
    ch = next(c for c in extract_statements(html) if c.kind == "income")
    S, E = "2023-01-01", "2023-12-31"
    f = _facts([("Revenues", S, E, 5000e6), ("OperatingIncomeLoss", S, E, 700e6), ("ResearchAndDevelopmentExpense", S, E, 1200e6), ("GrossProfit", S, E, 2000e6),
                ("SellingGeneralAndAdministrativeExpense", S, E, 70e6)])
    stats = {}
    lab = {fact["concept"]: fact["source_span"].split(" | ")[0] for fact in label_chunk(ch, f, "10-K", stats)}
    assert lab["OperatingIncomeLoss"] == "Income (loss) from operations"     # hint widened; value pass would agree
    assert "ResearchAndDevelopmentExpense" not in lab and stats["value_ambiguous"] >= 1   # 1,200 printed in two rows
    assert lab["GrossProfit"] == "Gross profit"
    assert "SellingGeneralAndAdministrativeExpense" not in lab                           # 70: fewer than 3 digits


def test_scale_missing_from_excerpt_is_dropped_and_old_years_too():
    from collections import Counter

    import build_examples as B
    ch = _chunk(BAL, scale_text=None)                                   # numbers in millions, no scale shown
    assert ch.scale == 1 and ch.scale_line is None
    co = {"cik": "0000000001", "split": "train"}
    filing = {"accession": "A1", "form": "10-K", "filed_date": "2024-02-20"}
    stats = Counter()
    assert B.label_filing([ch], _facts(BAL_FACTS), co, filing, "train", 2023, len, stats) == []
    assert stats["dropped: scale not in the excerpt"] == 1
    stats = Counter()
    assert B.label_filing([_chunk(BAL)], _facts(BAL_FACTS), co, filing, "train", 2024, len, stats) == []   # a 2023 table in a FY2024 filing
    assert stats["dropped: not the filing's own year"] == 1
    assert len(B.label_filing([_chunk(BAL)], _facts(BAL_FACTS), co, filing, "train", 2023, len, Counter())) == 1


def test_chunk_text_round_trip():
    from filings import chunk_from_text, extract_statements
    for c in extract_statements(HTML) + [_chunk(BAL)]:
        c.text = c.text or __import__("filings").render(c.scale_line, c.header_rows, c.body_rows)
        r = chunk_from_text(c.kind, c.text)
        assert (r.scale, r.scale_line, r.header_rows, r.body_rows, r.text) == (c.scale, c.scale_line, c.header_rows, c.body_rows, c.text)


def test_flow_fact_without_start_is_not_used():
    ch = {c.kind: c for c in extract_statements(HTML)}
    bad = FACTS.copy()
    bad.loc[bad.concept == "PaymentsToAcquirePropertyPlantAndEquipment", "start"] = None
    assert not any(f["concept"] == "PaymentsToAcquirePropertyPlantAndEquipment" for f in label_chunk(ch["cashflow"], bad, "10-K", {}))



def test_value_pass_labels_every_year_of_a_row():
    rows = [("Net sales", "900,000", "800,000"), ("Cost of sales", "600,000", "500,000"), ("Gross margin", "300,000", "300,000"),
            ("Selling, engineering and administration", "77,777", "62,286"), ("Operating earnings", "222,223", "237,714"),
            ("Interest expense", "2,223", "2,714"), ("Earnings before income taxes", "220,000", "235,000"),
            ("Provision for income taxes", "70,000", "75,000"), ("Net earnings", "150,000", "160,000")]
    html = _table([("", "2012", "2011")] + rows)                                       # (in thousands)
    from filings import extract_statements
    ch = next(c for c in extract_statements(html) if c.kind == "income")
    f = _facts([("SellingGeneralAndAdministrativeExpense", "2012-01-01", "2012-12-31", 77_777e3),
                ("SellingGeneralAndAdministrativeExpense", "2011-01-01", "2011-12-31", 62_286e3)])
    sga = sorted(x["value"] for x in label_chunk(ch, f, "10-K", {}) if x["concept"] == "SellingGeneralAndAdministrativeExpense")
    assert sga == [62286, 77777]                         # both years (the first version stopped after one)


def test_par_value_per_share_is_not_eps():
    rows = BAL[:-1] + [("Common stock, $0.01 par value per share; 2,500 shares authorized", "8", "8"), BAL[-1]]
    f = _facts(BAL_FACTS + [("EarningsPerShareBasic", "2023-01-01", END, 8.0)])
    lab = label_chunk(_chunk(rows), f, "10-K", {})
    assert not any(x["concept"] == "EarningsPerShareBasic" for x in lab)


def test_nci_equity_tag_used_per_filing():
    nci = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"
    def cf(with_main):
        e = lambda v, accn: {"end": END, "val": v, "accn": accn, "form": "10-K", "filed": "2024-02-01"}
        g = {nci: {"units": {"USD": [e(-2969e6, "A1"), e(-2969e6, "A2")]}}, "Assets": {"units": {"USD": [e(12000e6, "A1"), e(12000e6, "A2")]}}}
        if with_main:
            g["StockholdersEquity"] = {"units": {"USD": [e(-3100e6, "A2")]}}               # only the later filing tags it
        return {"facts": {"us-gaap": g}}
    facts = extract_facts(cf(True), keep_all_tags=True)
    a1 = label_chunk(_chunk(BAL), facts[facts.accn == "A1"], "10-K", {})
    a2 = label_chunk(_chunk(BAL), facts[facts.accn == "A2"], "10-K", {})
    assert [x["value"] for x in a1 if x["concept"] == "StockholdersEquity"] == [-2969]   # filing without the main tag
    assert not any(x["concept"] == "StockholdersEquity" for x in a2)                       # 2,969 is not its parent equity



def test_fiscal_periods_from_edgar_metadata():
    import build_examples as B
    fl = pd.DataFrame({"accession": ["a", "b", "c", "d", "e", "f"], "form": ["10-K", "10-K/A", "10-K", "10-KT", "10-K", "10-Q"],
                       "report_date": ["2021-12-31", "2021-12-31", "2022-12-31", "2023-06-30", "2024-06-29", "2024-09-28"]})
    p = B.fiscal_periods(fl)
    assert p["a"] == (None, "2021-12-31")                         # first report: start unknown
    assert p["c"] == ("2022-01-01", "2022-12-31")
    assert p["d"] == (None, "2023-06-30")                         # 6-month transition period: not a year
    assert p["e"] == ("2023-07-01", "2024-06-29")                 # after the 10-KT
    assert "b" not in p and "f" not in p                          # amendments and 10-Qs are not annual reports


def test_fiscal_year_line_and_period_checks():
    from collections import Counter

    import build_examples as B
    from filings import extract_statements
    ch = {c.kind: c for c in extract_statements(HTML)}
    co = {"cik": "0000320193", "split": "test"}
    base = {"accession": "0000320193-24-000123", "form": "10-K", "filed_date": "2024-11-01"}
    good = dict(base, fy_start="2023-10-01", fy_end="2024-09-28")
    ex = B.label_filing([ch["income"]], FACTS, co, good, "test_main", 2024, len, Counter())
    assert len(ex) == 1 and "Fiscal year of this filing: 2023-10-01 to 2024-09-28.\n\nExcerpt:\n" in ex[0]["prompt"]
    stats = Counter()
    assert B.label_filing([ch["income"]], FACTS, co, dict(base, fy_start="2023-10-01", fy_end="2024-09-27"),
                          "test_main", 2024, len, stats) == []
    assert stats["dropped: period end differs from EDGAR reportDate"] == 1
    stats = Counter()
    assert B.label_filing([ch["income"]], FACTS, co, dict(base, fy_start=None, fy_end="2024-09-28"),
                          "test_main", 2024, len, stats) == []                  # flows need the start date
    assert stats["dropped: period start differs from EDGAR (or unknown)"] == 1
    assert len(B.label_filing([ch["balance"]], FACTS, co, dict(base, fy_start=None, fy_end="2024-09-28"),
                              "test_main", 2024, len, Counter())) == 1          # a balance sheet does not
    q4 = pd.concat([FACTS, _facts([("Revenues", "2024-06-30", "2024-09-28", 391_035e6)], accn=FACTS.accn.iloc[0])])
    q4 = q4[~((q4.concept == "Revenues") & (q4.end == "2024-09-28") & (q4.start == "2023-10-01"))]
    stats = Counter()
    ex = B.label_filing([ch["income"]], q4, co, good, "test_main", 2024, len, stats)
    assert stats["dropped facts: not a full year"] == 1 and not any(
        f["concept"] == "Revenues" and f["period_end"] == "2024-09-28" for e in ex for f in e["target"]["facts"])


def test_lenient_scoring_by_period_label():
    from extractor_eval import score_example
    prompt = "x\n\nExcerpt:\n(in millions)\nNet sales | 391,035 | 383,285"
    g = [{"concept": "Revenues", "value": 391035, "scale": 1000000, "unit": "USD", "period_start": "2023-10-01",
          "period_end": "2024-09-28", "period_label": "FY2024", "source_span": "Net sales | 391,035 | 383,285"}]
    p = json.dumps({"facts": [dict(g[0], period_start="2024-01-01", period_end="2024-12-31")]})   # right number, guessed dates
    assert score_example(prompt, p, g)["value_ok"] == 0 and score_example(prompt, p, g, key="period_label")["value_ok"] == 1


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
