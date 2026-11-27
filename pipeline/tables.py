"""Fundamentals tables from extractor examples, in the schema the fundamental templates read (`auditor.fundamentals`).

One row per fact of a filing's own fiscal year: value in plain units (printed value x scale, printed sign), the period,
the filing (form, filed_date, accession from EDGAR metadata, never from the model) and ``available_from`` = the first
trading day after the filing date. A fact read from two statements of one filing (net income in the income statement
and the cash flow statement) is taken from the statement it belongs to.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HOME = {"Revenues": "income", "CostOfRevenue": "income", "GrossProfit": "income", "ResearchAndDevelopmentExpense": "income",
        "SellingGeneralAndAdministrativeExpense": "income", "OperatingIncomeLoss": "income",
        "IncomeTaxExpenseBenefit": "income", "NetIncomeLoss": "income", "EarningsPerShareBasic": "income",
        "EarningsPerShareDiluted": "income", "WeightedAverageNumberOfDilutedSharesOutstanding": "income",
        "NetCashProvidedByUsedInOperatingActivities": "cashflow", "NetCashProvidedByUsedInInvestingActivities": "cashflow",
        "PaymentsToAcquirePropertyPlantAndEquipment": "cashflow"}   # everything else: balance
COLUMNS = ["cik", "ticker", "concept", "value", "unit", "period_start", "period_end", "duration_days", "form",
           "filed_date", "accession", "available_from", "is_first_report", "tag", "source", "source_span"]


def load_examples(path) -> list:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_outputs(path) -> dict:
    """{example id: model output text} from an eval run file (`<model>_<split>.jsonl`)."""
    with open(path, encoding="utf-8") as f:
        return {r["id"]: r.get("output", "") for r in map(json.loads, filter(str.strip, f))}


def _parse(text):
    sys.path.insert(0, str(ROOT / "extractor"))
    from extractor_eval import parse_output
    facts, err = parse_output(text or "")
    return facts or []


def facts_table(examples, trading_days, tickers, outputs=None, source=None) -> pd.DataFrame:
    """examples: extractor examples (with gold targets); outputs: {id: model text} (None: the gold targets, i.e. an
    error-free extractor); tickers: {cik: ticker}; trading_days: sorted DatetimeIndex for ``available_from``."""
    rows = []
    for ex in examples:
        facts = ex["target"]["facts"] if outputs is None else _parse(outputs.get(ex["id"]))
        fl, kind, cik = ex["meta"]["filing"], ex["meta"]["kind"], str(ex["meta"]["group"]).zfill(10)
        for f in facts:
            try:
                value = float(f["value"]) * float(f["scale"])
                end = pd.Timestamp(f["period_end"])
                start = pd.Timestamp(f["period_start"]) if f.get("period_start") else pd.NaT
            except (KeyError, TypeError, ValueError):
                continue                                         # unparseable fact: as if not extracted
            rows.append({"cik": cik, "ticker": tickers.get(cik, cik), "concept": f["concept"], "value": value,
                         "unit": f.get("unit"), "period_start": start, "period_end": end,
                         "duration_days": (end - start).days if start is not pd.NaT else np.nan,
                         "form": fl["form"], "filed_date": pd.Timestamp(fl["filed_date"]), "accession": fl["accession"],
                         "is_first_report": True, "tag": None, "source": source or ("gold" if outputs is None else "extractor"),
                         "source_span": f.get("source_span"), "_home": HOME.get(f["concept"], "balance") == kind})
    df = pd.DataFrame(rows)
    if df.empty:
        return pd.DataFrame(columns=COLUMNS)
    df = (df.sort_values(["accession", "concept", "period_end", "_home"], ascending=[True, True, True, False])
            .drop_duplicates(["accession", "concept", "period_start", "period_end"]).drop(columns="_home"))
    pos = trading_days.searchsorted(df["filed_date"].values, side="right")
    df["available_from"] = [trading_days[i] if i < len(trading_days) else pd.NaT for i in pos]
    return df[COLUMNS].reset_index(drop=True)


def xbrl_table(path=None, accessions=None, forms=("10-K",), first_reports=True) -> pd.DataFrame:
    """Arpita's XBRL table (preferred tag per concept) restricted to the given filings: what a pipeline without the
    extractor would use. ``first_reports``: only first reports (a 10-K's own year), as the extractor sees them."""
    from auditor.fundamentals import load_fundamentals
    t = load_fundamentals(path) if path else load_fundamentals()
    t = t[t["form"].isin(forms)]
    if first_reports:
        t = t[t["is_first_report"].astype(bool)]
    if accessions is not None:
        t = t[t["accession"].isin(set(accessions))]
    return t.reset_index(drop=True)
