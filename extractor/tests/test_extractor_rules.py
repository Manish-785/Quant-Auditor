"""Rules decided 2026-10-30 (context.md section 6 / 7): printed sign kept and magnitudes matched, tolerance at the
printed precision, total equity incl. NCI only as a company-level fallback, Jan 1-7 period ends in the previous year.

    python extractor/tests/test_extractor_rules.py      (or pytest)
"""
import json, pathlib, sys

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


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
