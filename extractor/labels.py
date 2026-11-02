"""Label a statement chunk from XBRL companyfacts (ground truth) by matching printed numbers.

Two passes (2026-10-30):
  1. hint: the row label looks like the concept (HINTS) and a cell matches one of the concept's periods;
  2. value: a statement concept still unlabelled whose XBRL value is printed in exactly ONE row of the chunk (at least
     3 digits, in a row not labelled yet and not looking like another concept, and not also fitting another period) is
     labelled there. (Columns are not used: empty cells are dropped, so column positions differ between rows.) Company-specific wordings ("Total Cheniere stockholders' equity", "Net cash provided by operations") were
     left out before, which taught the model to skip visible facts (5.9% of printed statement facts).
"""
import re

import pandas as pd

from common import INSTANT_CONCEPTS, PER_SHARE, UNIT_OF
from filings import parse_number
from xbrl import period_label

HINTS = {c: re.compile(p, re.I) for c, p in {
    "Revenues": r"revenue|net sales|total sales|^sales",
    "CostOfRevenue": r"cost of (revenue|sales|goods|products)|costs? of",
    "GrossProfit": r"gross (profit|margin)",
    "ResearchAndDevelopmentExpense": r"research and development|research, development",
    "SellingGeneralAndAdministrativeExpense": r"selling, general|general and administrative|SG&A",
    "OperatingIncomeLoss": r"operating (income|loss|profit)|income from operations|(loss|profit) from operations"
                           r"|\(loss\) from operations|operating \(loss\)",
    "IncomeTaxExpenseBenefit": r"income tax|provision for|taxes on income",
    "NetIncomeLoss": r"^net (income|earnings|loss)|net income \(loss\)",
    "EarningsPerShareBasic": r"basic|(earnings|income|loss)[^|]{0,40}per (common )?share",   # not "par value per share"
    "EarningsPerShareDiluted": r"diluted|assuming dilution",
    "WeightedAverageNumberOfDilutedSharesOutstanding": r"diluted|weighted.average|average (common )?shares|shares used",
    "Assets": r"^total assets",
    "AssetsCurrent": r"total current assets",
    "Liabilities": r"^total liabilities$",
    "LiabilitiesCurrent": r"total current liabilities",
    "StockholdersEquity": r"total (stockholders|shareholders)['’]? ?(equity|deficit)|total equity"
                          r"|total [^|]{0,40}(stockholders|shareholders)['’]?s? ?(equity|deficit)",
    "LiabilitiesAndStockholdersEquity": r"total liabilities and",
    "CashAndCashEquivalentsAtCarryingValue": r"cash and cash equivalents",
    "LongTermDebtNoncurrent": r"long-term debt|term debt|notes payable|senior notes",
    "NetCashProvidedByUsedInOperatingActivities": r"net cash.*operating|operating activities",
    "NetCashProvidedByUsedInInvestingActivities": r"net cash.*investing|investing activities",
    "PaymentsToAcquirePropertyPlantAndEquipment":
        r"(purchases?|payments?|acquisitions?|additions?|expenditures?).*(property|plant|equipment)|capital expenditures",
}.items()}

# concepts labelled by value alone, per statement (per-share values are too small to identify by value)
VALUE_ONLY = {
    "income": ["Revenues", "CostOfRevenue", "GrossProfit", "ResearchAndDevelopmentExpense",
               "SellingGeneralAndAdministrativeExpense", "OperatingIncomeLoss", "IncomeTaxExpenseBenefit", "NetIncomeLoss",
               "WeightedAverageNumberOfDilutedSharesOutstanding"],
    "balance": ["Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
                "LiabilitiesAndStockholdersEquity", "CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent"],
    "cashflow": ["NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInInvestingActivities",
                 "PaymentsToAcquirePropertyPlantAndEquipment"],
}
MIN_ABS = 100                    # value pass: printed numbers with at least 3 digits only
SHARES = {"WeightedAverageNumberOfDilutedSharesOutstanding"}


def scales_for(concept, chunk) -> list:
    """Multipliers a printed number of this concept can have in this chunk. Share counts follow "shares in
    thousands" when stated, else the money scale, and are sometimes printed in full (91,942,623 under "in millions")."""
    if concept in PER_SHARE:
        return [1]
    if concept in SHARES:
        return list(dict.fromkeys([getattr(chunk, "share_scale", None) or chunk.scale, chunk.scale, 1]))
    return [chunk.scale]


NCI_EQUITY = "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest"


def usable_facts(facts: pd.DataFrame) -> pd.DataFrame:
    """A flow concept tagged without a start date is a filer error (the fundamentals table drops it too).
    Total equity incl. noncontrolling interests counts as StockholdersEquity only in a filing that does not tag
    StockholdersEquity itself (companies switch tags between filings; a filing never mixes the two)."""
    if facts.empty:
        return facts
    facts = facts[~(~facts["concept"].isin(INSTANT_CONCEPTS) & facts["start"].isna())]
    if "tag" in facts and (facts["tag"] == "StockholdersEquity").any():
        facts = facts[facts["tag"] != NCI_EQUITY]
    return facts


def _matches(printed, dec, scale, vals) -> bool:
    tol = 0.5 * scale * 10 ** (-dec)                    # contract rule, at the printed precision; magnitudes
    return any(abs(abs(printed) * scale - abs(v)) <= tol + 1e-9 for v in vals)


def label_chunk(chunk, facts, form, stats: dict) -> list:
    """facts: this filing's rows from xbrl.extract_facts (already filtered to one accession).
    A cell matches a fact if the numbers agree at the PRINTED precision (magnitudes; the printed sign is kept)."""
    facts = usable_facts(facts)
    out, used, row_concept = [], set(), {}
    pkey = lambda s, e: (None if pd.isna(s) else s, e)
    periods = {}                                          # concept -> {(start, end): [values]}
    for c, s, e, v in zip(facts["concept"], facts["start"], facts["end"], facts["val"]):
        periods.setdefault(c, {}).setdefault(pkey(s, e), []).append(v)
    rows = []
    for row in chunk.body_rows:
        label, cells = row[0], row[1:]
        parsed = [(ci, *parse_number(cell)) for ci, cell in enumerate(cells)]
        rows.append((label, [(ci, v, dec) for ci, v, dec in parsed if v is not None], " | ".join(row)))

    def add(ri, ci, concept, per, printed, dec, scale):
        used.add((concept,) + per)
        row_concept.setdefault(ri, concept)
        vals = periods[concept][per]
        if all((printed < 0) != (v < 0) for v in vals if v != 0) and printed != 0:
            stats["sign_differs_from_xbrl"] = stats.get("sign_differs_from_xbrl", 0) + 1
        start, end = per
        out.append({"concept": concept, "value": int(printed) if dec == 0 else printed, "scale": scale,
                    "unit": UNIT_OF.get(concept, "USD"), "period_start": start, "period_end": end,
                    "period_label": period_label(start, end, form), "source_span": rows[ri][2]})

    # pass 1: the row label looks like the concept
    for ri, (label, cells, _) in enumerate(rows):
        if not cells or parse_number(label)[0] is not None:
            continue
        for concept, rx in HINTS.items():
            if not rx.search(label) or concept not in periods:
                continue
            for printed_ci, printed, dec in cells:
                for scale in scales_for(concept, chunk):
                    hit = [p for p, vals in periods[concept].items() if _matches(printed, dec, scale, vals)]
                    if hit:
                        break
                if not hit:
                    stats["no_match"] = stats.get("no_match", 0) + 1
                    continue
                if len(hit) > 1:
                    stats["ambiguous"] = stats.get("ambiguous", 0) + 1
                    continue
                if (concept,) + hit[0] in used:
                    continue
                add(ri, printed_ci, concept, hit[0], printed, dec, scale)

    # pass 2: the concept's value is printed in exactly one row
    for concept in VALUE_ONLY.get(chunk.kind, []):
        for per, vals in periods.get(concept, {}).items():
            if (concept,) + per in used:
                continue
            hits = []
            for ri, (label, cells, _) in enumerate(rows):
                if row_concept.get(ri, concept) != concept or any(rx.search(label) for c, rx in HINTS.items() if c != concept):
                    continue
                for ci, printed, dec in cells:
                    if abs(printed) < MIN_ABS:
                        continue
                    for scale in scales_for(concept, chunk):
                        if _matches(printed, dec, scale, vals):
                            hits.append((ri, ci, printed, dec, scale))
                            break
            if len(hits) != 1:
                if hits:
                    stats["value_ambiguous"] = stats.get("value_ambiguous", 0) + 1
                continue
            ri, ci, printed, dec, scale = hits[0]
            others = [p for p, vs in periods[concept].items() if p != per and _matches(printed, dec, scale, vs)]
            if others:
                continue                                   # the number fits two periods: skip, as in pass 1
            add(ri, ci, concept, per, printed, dec, scale)
            stats["value_only"] = stats.get("value_only", 0) + 1
    return out


def scale_not_in_excerpt(chunk, facts) -> bool:
    """The excerpt shows no scale, but its numbers are this filing's dollar facts in thousands or millions: the scale
    was stated somewhere the excerpt does not include, so the example cannot be answered from the excerpt."""
    if chunk.scale != 1 or chunk.scale_line is not None:
        return False
    money = usable_facts(facts)
    money = money[money["concept"].map(lambda c: UNIT_OF.get(c, "USD") == "USD")]["val"].abs().tolist()
    rows = 0
    for row in chunk.body_rows:
        nums = [x for x in (parse_number(c) for c in row[1:]) if x[0] is not None and abs(x[0]) >= MIN_ABS]
        if any(_matches(v, dec, sc, money) for v, dec in nums for sc in (1_000, 1_000_000)):
            rows += 1
    return rows >= 2
