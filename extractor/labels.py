"""Label a statement chunk from XBRL companyfacts (ground truth) by matching printed numbers."""
import re

import pandas as pd

from common import PER_SHARE, UNIT_OF
from filings import parse_number
from xbrl import period_label

HINTS = {c: re.compile(p, re.I) for c, p in {
    "Revenues": r"revenue|net sales|total sales|^sales",
    "CostOfRevenue": r"cost of (revenue|sales|goods|products)|costs? of",
    "GrossProfit": r"gross (profit|margin)",
    "ResearchAndDevelopmentExpense": r"research and development|research, development",
    "SellingGeneralAndAdministrativeExpense": r"selling, general|general and administrative|SG&A",
    "OperatingIncomeLoss": r"operating (income|loss|profit)|income from operations|(loss|profit) from operations",
    "IncomeTaxExpenseBenefit": r"income tax|provision for|taxes on income",
    "NetIncomeLoss": r"^net (income|earnings|loss)|net income \(loss\)",
    "EarningsPerShareBasic": r"basic",
    "EarningsPerShareDiluted": r"diluted",
    "WeightedAverageNumberOfDilutedSharesOutstanding": r"diluted|weighted.average|average (common )?shares|shares used",
    "Assets": r"^total assets",
    "AssetsCurrent": r"total current assets",
    "Liabilities": r"^total liabilities$",
    "LiabilitiesCurrent": r"total current liabilities",
    "StockholdersEquity": r"total (stockholders|shareholders)['’]? ?(equity|deficit)|total equity",
    "LiabilitiesAndStockholdersEquity": r"total liabilities and",
    "CashAndCashEquivalentsAtCarryingValue": r"cash and cash equivalents",
    "LongTermDebtNoncurrent": r"long-term debt|term debt|notes payable|senior notes",
    "NetCashProvidedByUsedInOperatingActivities": r"net cash.*operating|operating activities",
    "NetCashProvidedByUsedInInvestingActivities": r"net cash.*investing|investing activities",
    "PaymentsToAcquirePropertyPlantAndEquipment":
        r"(purchases?|payments?|acquisitions?|additions?|expenditures?).*(property|plant|equipment)|capital expenditures",
}.items()}


def label_chunk(chunk, facts: pd.DataFrame, form: str, stats: dict) -> list:
    """facts: this filing's rows from xbrl.extract_facts (already filtered to one accession).
    A cell matches a fact if the numbers agree at the PRINTED precision and the row label fits the concept."""
    out, used = [], set()
    for row in chunk.body_rows:
        label, cells = row[0], row[1:]
        if parse_number(label)[0] is not None:
            continue
        span = " | ".join(row)
        for concept, rx in HINTS.items():
            if not rx.search(label):
                continue
            fc = facts[facts["concept"] == concept]
            if fc.empty:
                continue
            scale = 1 if concept in PER_SHARE else chunk.scale
            for cell in cells:
                printed, dec = parse_number(cell)
                if printed is None:
                    continue
                tol = 0.5 * scale * 10 ** (-dec)           # contract rule, at the printed precision
                hit = fc[(abs(abs(printed) * scale - fc["val"].abs()) <= tol + 1e-9)]
                periods = hit[["start", "end"]].drop_duplicates()
                if len(periods) == 0:
                    stats["no_match"] = stats.get("no_match", 0) + 1
                    continue
                if len(periods) > 1:
                    stats["ambiguous"] = stats.get("ambiguous", 0) + 1
                    continue
                h = hit.iloc[0]
                key = (concept, h["start"], h["end"])
                if key in used:
                    continue
                used.add(key)
                if (printed < 0) != (h["val"] < 0):
                    stats["sign_differs_from_xbrl"] = stats.get("sign_differs_from_xbrl", 0) + 1
                start = None if pd.isna(h["start"]) else h["start"]
                out.append({"concept": concept, "value": int(printed) if dec == 0 else printed, "scale": scale,
                            "unit": UNIT_OF.get(concept, "USD"), "period_start": start, "period_end": h["end"],
                            "period_label": period_label(start, h["end"], form), "source_span": span})
    return out