import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, pandas as pd

from build_universe import assign_splits, price_ok
from build_examples import split_of
from filings import extract_statements, parse_number, split_to_fit, render
from labels import label_chunk
from xbrl import annual_coverage, available_from, build_fundamentals, extract_facts, period_label

def td(*vals): return "<tr>" + "".join(f"<td>{v}</td>" for v in vals) + "</tr>"
def ix(name, v, scale=6): return f'<ix:nonFraction name="us-gaap:{name}" contextRef="c1" scale="{scale}">{v}</ix:nonFraction>'

INCOME = ("<p>CONSOLIDATED STATEMENTS OF OPERATIONS</p><p>(In millions, except per-share amounts)</p><table>"
  + td("", "Years ended", "", "") + td("", "September 28, 2024", "", "September 30, 2023")
  + td("Net sales", "$", ix("Revenues", "391,035"), "$", "383,285")
  + td("Cost of sales", "", "210,352", "", "214,137") + td("Gross margin", "", "180,683", "", "169,148")
  + td("Research and development", "", "31,370", "", "29,915")
  + td("Selling, general and administrative", "", "26,097", "", "24,932")
  + td("Operating income", "", "123,216", "", "114,301")
  + td("Provision for income taxes", "", "29,749", "", "16,741")
  + td("Net income", "$", ix("NetIncomeLoss", "93,736"), "$", "96,995")
  + td("Earnings per share:", "", "", "") + td("Basic", "$", "6.11", "$", "6.16") + td("Diluted", "$", "6.08", "$", "6.13")
  + "</table>")
BALANCE = ("<table>" + td("(in millions)", "", "") + td("", "September 28, 2024", "September 30, 2023")
  + td("Cash and cash equivalents", "$", "29,943", "$", "29,965") + td("Total current assets", "152,987", "143,566")
  + td("Total assets", "364,980", "352,583") + td("Total current liabilities", "176,392", "145,308")
  + td("Long-term debt", "85,750", "95,281") + td("Total liabilities", "308,030", "290,437")
  + td("Total shareholders’ equity", "56,950", "62,146") + td("Total liabilities and shareholders’ equity", "364,980", "352,583")
  + "</table>")
CASH = ("<p>Cash flows, in millions</p><table>" + td("", "2024", "2023")
  + td("Depreciation and amortization", "11,445", "11,519") + td("Net cash provided by operating activities", "118,254", "110,543")
  + td("Payments for acquisition of property, plant and equipment", "(9,447", ")", "(10,959", ")")
  + td("Net cash used in investing activities", "(2,935", ")", "3,705") + td("Net cash used in financing activities", "(121,983", ")", "(108,488", ")")
  + td("Net decrease in cash", "(6,577", ")", "(5,625", ")") + td("Cash at end", "29,943", "35,929") + td("Taxes paid", "26,102", "18,679")
  + "</table>")
HTML = ('<html><body><ix:header><ix:hidden><ix:nonNumeric name="dei:EntityRegistrantName">LEAK</ix:nonNumeric>'
        '</ix:hidden></ix:header>' + INCOME + "<p>Selected</p><table><tr><td>x</td></tr></table>" + BALANCE + CASH + "</body></html>")

def facts_for(rows):
    return pd.DataFrame(rows, columns=["concept", "start", "end", "val"]).assign(accn="0000320193-24-000123")

FACTS = facts_for([
    ("Revenues", "2023-10-01", "2024-09-28", 391_035e6), ("Revenues", "2022-10-01", "2023-09-30", 383_285e6),
    ("NetIncomeLoss", "2023-10-01", "2024-09-28", 93_736e6),
    ("EarningsPerShareBasic", "2023-10-01", "2024-09-28", 6.11), ("EarningsPerShareDiluted", "2023-10-01", "2024-09-28", 6.08),
    ("Assets", None, "2024-09-28", 364_980e6), ("Assets", None, "2023-09-30", 352_583e6),
    ("PaymentsToAcquirePropertyPlantAndEquipment", "2023-10-01", "2024-09-28", 9_447e6),
    ("NetCashProvidedByUsedInOperatingActivities", "2023-10-01", "2024-09-28", 118_254e6)])

def test_parse_number():
    assert parse_number("(1,234)") == (-1234.0, 0) and parse_number("6.11") == (6.11, 2)
    assert parse_number("—")[0] is None and parse_number("Total")[0] is None and parse_number("12%")[0] is None

def test_statements_found_scales_and_no_leak():
    ch = {c.kind: c for c in extract_statements(HTML)}
    assert set(ch) == {"income", "balance", "cashflow"}
    assert all(c.scale == 1_000_000 for c in ch.values()), {k: c.scale for k, c in ch.items()}
    assert ch["income"].scale_line.lower().startswith("(in millions")
    for c in ch.values():
        c.text = render(c.scale_line, c.header_rows, c.body_rows)
        assert "LEAK" not in c.text and "us-gaap" not in c.text and "ix:" not in c.text and "$" not in c.text.replace("(In millions, except per-share amounts)", "")
    assert "(9,447)" in ch["cashflow"].text          # split "(9,447" + ")" cells re-joined

def test_missing_scale_is_flagged():
    h = HTML.replace("(In millions, except per-share amounts)", "").replace("(in millions)", "").replace("in millions", "")
    ch = {c.kind: c for c in extract_statements(h)}
    assert all("scale_missing" in c.flags and c.scale == 1 for c in ch.values())

def test_labels_values_precision_signs_and_spans():
    ch = {c.kind: c for c in extract_statements(HTML)}
    st = {}
    inc = label_chunk(ch["income"], FACTS, "10-K", st)
    by = {(f["concept"], f["period_end"]): f for f in inc}
    assert by[("Revenues", "2024-09-28")]["value"] == 391035 and by[("Revenues", "2024-09-28")]["scale"] == 1_000_000
    assert ("Revenues", "2023-09-30") in by                      # prior-year comparative column found too
    assert by[("EarningsPerShareBasic", "2024-09-28")]["value"] == 6.11 and by[("EarningsPerShareBasic", "2024-09-28")]["scale"] == 1
    assert by[("EarningsPerShareDiluted", "2024-09-28")]["unit"] == "USD/shares"
    assert by[("Revenues", "2024-09-28")]["period_label"] == "FY2024"
    text = render(ch["income"].scale_line, ch["income"].header_rows, ch["income"].body_rows)
    assert all(f["source_span"] in text for f in inc)            # spans are verbatim substrings of the chunk
    bal = label_chunk(ch["balance"], FACTS, "10-K", st)
    assert {f["period_start"] for f in bal if f["concept"] == "Assets"} == {None}
    cf = label_chunk(ch["cashflow"], FACTS, "10-K", st)
    capex = next(f for f in cf if f["concept"] == "PaymentsToAcquirePropertyPlantAndEquipment")
    assert capex["value"] == -9447 and st["sign_differs_from_xbrl"] >= 1   # printed negative vs XBRL positive

def test_eps_tolerance_is_precision_aware():
    ch = {c.kind: c for c in extract_statements(HTML)}
    wrong = FACTS.copy()
    wrong.loc[wrong.concept == "EarningsPerShareBasic", "val"] = 6.40       # 0.29 off: must NOT match
    inc = label_chunk(ch["income"], wrong, "10-K", {})
    assert not any(f["concept"] == "EarningsPerShareBasic" and f["period_end"] == "2024-09-28" for f in inc)

def test_split_repeats_header_and_scale_line():
    c = extract_statements(HTML)[0]
    parts = split_to_fit(c, 60, lambda t: len(t) // 3)
    assert len(parts) > 1
    for p in parts:
        assert p.text.startswith(c.scale_line) and all(" | ".join(h) in p.text for h in c.header_rows)

def cf_json():
    def e(start, end, val, accn, form, filed, fy=2024, fp="FY"):
        d = {"end": end, "val": val, "accn": accn, "form": form, "filed": filed, "fy": fy, "fp": fp}
        if start: d["start"] = start
        return d
    return {"facts": {"us-gaap": {
        "Revenues": {"units": {"USD": [e("2022-01-01", "2022-12-31", 100, "A1", "10-K", "2023-02-10", 2022),
                                       e("2022-01-01", "2022-12-31", 100, "A2", "10-K", "2024-02-12", 2024)]}},      # repeated comparative
        "SalesRevenueNet": {"units": {"USD": [e("2022-01-01", "2022-12-31", 100, "A1", "10-K", "2023-02-10", 2022)]}},  # same fact, other tag
        "NetIncomeLoss": {"units": {"USD": [e("2022-01-01", "2022-12-31", 10, "A1", "10-K", "2023-02-10"),
                                            e("2022-01-01", "2022-12-31", 11, "A3", "10-K/A", "2023-06-01")]}},      # amendment excluded
        "Assets": {"units": {"USD": [e(None, "2022-12-31", 500, "A1", "10-K", "2023-02-10")]}}}}}

def test_fundamentals_table():
    f = extract_facts(cf_json())
    assert len(f[f.concept == "Revenues"]) == 2 and (f.form != "10-K/A").all()      # tags merged, amendment dropped
    days = pd.bdate_range("2023-01-02", "2024-12-31")
    t = build_fundamentals(f, 1, "TST", days)
    r = t[t.concept == "Revenues"].sort_values("filed_date")
    assert list(r["is_first_report"]) == [True, False]                               # restated comparative is not first report
    assert r.iloc[0]["available_from"] == pd.Timestamp("2023-02-13")                 # Fri 2023-02-10 -> next trading day Mon
    assert t[t.concept == "Assets"].iloc[0]["period_start"] is None or pd.isna(t[t.concept == "Assets"].iloc[0]["period_start"])
    assert annual_coverage(f)["Revenues"] == 1

def test_period_labels_and_available_from():
    assert period_label("2024-01-01", "2024-12-31", "10-K") == "FY2024"
    assert period_label("2024-04-01", "2024-06-30", "10-Q") == "Q2 2024"
    assert period_label(None, "2024-06-30", "10-Q") == "Q2 2024"
    d = pd.bdate_range("2024-01-01", "2024-01-10")
    assert pd.isna(available_from("2024-01-10", d))                      # after the calendar end
    assert pd.isna(available_from("2023-06-01", d))                      # BEFORE the calendar start: no clamping

def test_price_ok_and_splits():
    ref = pd.bdate_range("2010-12-01", "2026-01-05")
    good = pd.Series(1.0, index=ref)
    assert price_ok(good, ref)
    assert not price_ok(good[good.index >= "2013-01-01"], ref)                         # IPO after 2011
    assert not price_ok(good[good.index <= "2024-06-01"], ref)                         # delisted
    holes = good.copy(); holes.iloc[np.arange(400, 520)] = np.nan
    assert not price_ok(holes, ref)                                                    # long gap
    s = assign_splits([f"{i:010d}" for i in range(250)])
    assert pd.Series(s).value_counts().to_dict() == {"train": 200, "val": 25, "test": 25}
    assert split_of("test", 2024) == "test_main" and split_of("train", 2024) == "test_known_company"
    assert split_of("test", 2023) is None and split_of("val", 2024) is None and split_of("train", 2023) == "train"



def test_spaced_parentheses_negative_numbers():
    assert parse_number("( 1,427 )") == (-1427.0, 0) and parse_number("( 26,273)") == (-26273.0, 0)
    assert parse_number("$ (1,234)")[0] == -1234.0 and parse_number("(0.43 )") == (-0.43, 2)
    from filings import table_rows
    from bs4 import BeautifulSoup
    t = BeautifulSoup("<table><tr><td>Net loss</td><td>(<ix:nonfraction>1,427</ix:nonfraction>)</td></tr></table>", "lxml").table
    assert table_rows(t)[0][1] == "(1,427)"          # chunk text itself is normalised

def test_alias_tags_and_keep_all_tags():
    def e(val, accn="A1"):
        return {"start": "2022-01-01", "end": "2022-12-31", "val": val, "accn": accn, "form": "10-K", "filed": "2023-02-01"}
    cf = {"facts": {"us-gaap": {
        "CostOfGoodsAndServicesSold": {"units": {"USD": [e(60)]}},
        "CostOfRevenue": {"units": {"USD": [e(80)]}},
        "EarningsPerShareBasicAndDiluted": {"units": {"USD/shares": [e(-0.43)]}}}}}
    pref = extract_facts(cf)
    assert pref[pref.concept == "CostOfRevenue"]["val"].tolist() == [80]                 # canonical tag wins for the table
    assert set(pref[pref.concept.str.startswith("EarningsPerShare")].concept) == {"EarningsPerShareBasic", "EarningsPerShareDiluted"}
    allv = extract_facts(cf, keep_all_tags=True)
    assert sorted(allv[allv.concept == "CostOfRevenue"]["val"]) == [60, 80]               # labeller can match either printed value


def test_total_equity_tag_is_company_level_fallback_only():
    def e(val, accn):
        return {"start": None, "end": "2022-12-31", "val": val, "accn": accn, "form": "10-K", "filed": "2023-02-01"}
    both = {"facts": {"us-gaap": {"StockholdersEquity": {"units": {"USD": [e(90, "A1")]}},
            "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": {"units": {"USD": [e(100, "A1"), e(101, "A2")]}}}}}
    only_total = {"facts": {"us-gaap": {"StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": {"units": {"USD": [e(100, "A1")]}}}}}
    assert extract_facts(both)["val"].tolist() == [90]                       # parent equity only; no mixing across filings
    assert extract_facts(only_total)["val"].tolist() == [100]                # fallback when the main tag never appears
    # 2026-10-30: the labeller follows the same company-level rule, so a printed "Total equity" (incl. NCI) row is not
    # labelled StockholdersEquity when the company reports parent equity (was [90, 100, 101])
    assert sorted(extract_facts(both, keep_all_tags=True)["val"]) == [90]
    assert extract_facts(only_total, keep_all_tags=True)["val"].tolist() == [100]


def test_impossible_rows_dropped_before_first_report():
    def e(start, end, val, accn, filed):
        d = {"end": end, "val": val, "accn": accn, "form": "10-K", "filed": filed}
        if start: d["start"] = start
        return d
    cf = {"facts": {"us-gaap": {"Revenues": {"units": {"USD": [
        e("2022-01-01", "2022-12-31", 100, "A1", "2023-02-10"),
        e("2022-01-01", "2022-12-31", 100, "A0", "2022-06-01"),          # period ends after it was filed: impossible
        e("2023-05-01", "2023-01-01", 7, "A2", "2023-06-01")]}},
        "NetIncomeLoss": {"units": {"USD": [e(None, "2022-12-31", 5, "A3", "2023-03-01")]}}}}}   # flow concept with no start
    dropped = []
    t = build_fundamentals(extract_facts(cf), 1, "TST", pd.bdate_range("2005-01-03", "2026-10-01"), dropped)
    assert len(t) == 1 and t.iloc[0]["accession"] == "A1" and bool(t.iloc[0]["is_first_report"])
    assert sorted(dropped[0]["reason"]) == ["flow concept without period_start", "period_end after filed_date", "period_start >= period_end"]


def test_sec_client_gives_up_cleanly_and_run_survives():
    import os, tempfile, common, requests as rq
    os.environ["SEC_USER_AGENT"] = "T t@x.com"
    class R: status_code = 403; content = b""
    class S:
        headers = {}
        n = 0
        def get(self, url, timeout):
            S.n += 1
            return R()
    common.time.sleep = lambda x: None
    sec = common.SEC(cache_dir=tempfile.mkdtemp()); sec.s = S()
    try:
        sec.get("https://www.sec.gov/x"); assert False
    except RuntimeError as e:
        assert "last status: 403" in str(e) and S.n == 8
    from build_examples import safe_process
    res = safe_process(sec, {"cik": "1", "split": "train"}, {"accession": "A", "report_date": "2020-12-31", "primary_doc": "d.htm",
                       "filed_date": "2021-02-01", "form": "10-K"}, pd.DataFrame({"accn": ["A"]}), lambda t: 1, pathlib.Path(tempfile.mkdtemp()),
                       "test-version")                                   # build version argument added 2026-10-30
    assert "failed" in res and "giving up" in res["failed"]          # recorded, not raised


def test_summary_table_is_not_picked_as_a_statement():
    summary = ("<table>" + td("", "2024", "2023", "2022")
        + td("Net sales", "100", "90", "80") + td("Net income", "10", "9", "8") + td("Income tax expense", "3", "2", "2")
        + td("Earnings per share", "1.0", "0.9", "0.8") + td("Operating income", "12", "11", "9")
        + td("Total assets", "500", "450", "400") + td("Total liabilities", "300", "280", "250")
        + td("Total shareholders' equity", "200", "170", "150") + td("Cash and cash equivalents", "50", "40", "30") + "</table>")
    html = "<html><body>" + summary + INCOME + BALANCE + CASH + "</body></html>"
    kinds = {c.kind: c for c in extract_statements(html)}
    assert set(kinds) == {"income", "balance", "cashflow"}
    assert "Net sales | 391,035" in render(kinds["income"].scale_line, kinds["income"].header_rows, kinds["income"].body_rows)


def test_filter_mixed_flags_foreign_concepts():
    from filter_mixed import foreign_concepts
    ex = lambda kind, cs: {"meta": {"kind": kind}, "target": {"facts": [{"concept": c} for c in cs]}}
    assert foreign_concepts(ex("income", ["Revenues", "NetIncomeLoss", "EarningsPerShareBasic"])) == set()
    assert foreign_concepts(ex("income", ["Revenues", "Assets"])) == {"Assets"}
    assert foreign_concepts(ex("cashflow", ["NetIncomeLoss", "CashAndCashEquivalentsAtCarryingValue",
                                            "NetCashProvidedByUsedInOperatingActivities"])) == set()
    assert foreign_concepts(ex("balance", ["Assets", "NetCashProvidedByUsedInOperatingActivities"])) == {"NetCashProvidedByUsedInOperatingActivities"}


def test_c1_fix_and_finalize_current_period_only():
    from filings import fix_c1
    from finalize_extractor_data import finalize
    assert fix_c1("a\x97b\x92s") == "a\u2014b\u2019s" and fix_c1("x\x81y") == "xy"
    span = "Net sales | 391,035 | 383,285 | \x97"
    prompt = "Extract ... Omit any concept that is not in the excerpt; never compute.\n\nExcerpt:\n" + span
    mk = lambda end, v: {"concept": "Revenues", "value": v, "period_end": end, "source_span": span}
    ex = {"id": "e1", "prompt": prompt, "target": {"facts": [mk("2024-09-28", 391035), mk("2023-09-30", 383285)]}, "meta": {}}
    cur = finalize(ex, True)
    assert [f["period_end"] for f in cur["target"]["facts"]] == ["2024-09-28"]
    assert "most recent period" in cur["prompt"] and "\x97" not in cur["prompt"]
    assert all(f["source_span"] in cur["prompt"] for f in cur["target"]["facts"])
    assert len(finalize(ex, False)["target"]["facts"]) == 2          # --all-periods keeps every column
    assert len(ex["target"]["facts"]) == 2                           # input not mutated


def test_extractor_eval_and_reward():
    import json as js
    from extractor_eval import evaluate, reward, score_example
    prompt = ("Instruction\n\nExcerpt:\n(in millions)\nNet sales | 391,035 | 383,285\nBasic | 6.11 | 6.16\n"
              "Net income | 93,736 | 96,995")
    g = [{"concept": "Revenues", "value": 391035, "scale": 1000000, "unit": "USD", "period_end": "2024-09-28", "period_start": "2023-10-01",
          "period_label": "FY2024", "source_span": "Net sales | 391,035 | 383,285"},
         {"concept": "EarningsPerShareBasic", "value": 6.11, "scale": 1, "unit": "USD/shares", "period_end": "2024-09-28",
          "period_start": "2023-10-01", "period_label": "FY2024", "source_span": "Basic | 6.11 | 6.16"}]
    out = lambda facts: js.dumps({"facts": facts})
    cp = lambda **kw: [dict(f, **kw) for f in g]
    perfect = score_example(prompt, out(g), g)
    assert (perfect["value_ok"], perfect["unit_scale_ok"], perfect["span_ok"], perfect["unsupported"]) == (2, 2, 2, 0)
    assert abs(reward(prompt, out(g), g) - 1.0) < 1e-9
    # invalid JSON / schema
    assert reward(prompt, "not json", g) == -1.0 and score_example(prompt, "not json", g)["error"] == "invalid_json"
    assert score_example(prompt, out([{"concept": "Nope"}]), g)["error"] == "bad_schema"
    # wrong number that is not in its span = hallucination, and costs reward
    bad = [dict(g[0], value=391036), g[1]]
    s = score_example(prompt, out(bad), g)
    assert s["value_ok"] == 1 and s["unsupported"] == 1 and reward(prompt, out(bad), g) < 0.3
    # right printed number, wrong multiplier = scale error (not a plain value error)
    s = score_example(prompt, out([dict(g[0], scale=1000), g[1]]), g)
    assert s["scale_errors"] == 1 and s["wrong"][0]["why"] == "scale"
    # same quantity re-expressed with a different scale/unit string: value ok, unit/scale not
    s = score_example(prompt, out([dict(g[0], value=391.035, scale=1000000000), g[1]]), g)
    assert s["value_ok"] == 2 and s["unit_scale_ok"] == 1
    # per-share precision: 6.15 is not 6.11
    assert score_example(prompt, out([g[0], dict(g[1], value=6.15)]), g)["value_ok"] == 1
    # span invented (not in the excerpt)
    assert score_example(prompt, out([dict(g[0], source_span="Net sales | 391,035 | 1")]), g)["unsupported"] == 1
    # missing fact lowers recall; an extra but supported fact is NOT a hallucination
    extra = dict(g[0], concept="NetIncomeLoss", value=93736, source_span="Net income | 93,736 | 96,995")
    s = score_example(prompt, out([g[0], g[1], extra]), g)
    assert s["extra_supported"] == 1 and s["unsupported"] == 0 and len(s["missed"]) == 0
    assert score_example(prompt, out([g[0]]), g)["missed"] == [("EarningsPerShareBasic", "2024-09-28")]
    # duplicates of one key are not double counted
    assert score_example(prompt, out([g[0], g[0], g[1]]), g)["value_ok"] == 2
    ex = [{"id": "a", "prompt": prompt, "target": {"facts": g}}, {"id": "b", "prompt": prompt, "target": {"facts": g}}]
    rep, errs = evaluate(ex, {"a": out(g), "b": "garbage"})
    assert rep["schema_valid_rate"] == 0.5 and rep["value_recall"] == 0.5 and rep["hallucination_rate"] == 0.0 and len(errs) == 1
    assert rep["per_concept_recall"]["Revenues"] == 0.5


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)