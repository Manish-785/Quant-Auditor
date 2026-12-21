"""companyfacts -> clean fact table for the 22 concepts, and the point-in-time fundamentals table."""
import pandas as pd
from common import (
    CONCEPTS,
    DIFFERENT_QUANTITY_TAGS,
    FORMS,
    INSTANT_CONCEPTS,
    TAGS_FOR,
    UNIT_OF,
    pad_cik,
)


def extract_facts(cf: dict, keep_all_tags: bool = False) -> pd.DataFrame:
    """One row per (concept, start, end, accession). fy/fp are NOT used: they describe the filing.
    Several tags can carry one concept (TAGS_FOR). Fundamentals table: keep the preferred tag only.
    Labelling (keep_all_tags=True): keep every distinct value, so a printed number can match the right tag."""
    gaap = cf.get("facts", {}).get("us-gaap", {})
    rows = []
    for concept in CONCEPTS:
        for pref, tag in enumerate(TAGS_FOR[concept]):
            node = gaap.get(tag)
            if not node:
                continue
            for e in node.get("units", {}).get(UNIT_OF.get(concept, "USD"), []):
                if e.get("form") in FORMS:
                    rows.append((concept, tag, pref, e.get("start"), e["end"], e["val"], e["accn"], e["form"], e["filed"]))
    cols = ["concept", "tag", "pref", "start", "end", "val", "accn", "form", "filed"]
    df = pd.DataFrame(rows, columns=cols)
    if df.empty:
        return df.drop(columns=["pref"]).assign(unit=None, duration_days=None)
    # A tag that measures a different quantity (total equity incl. noncontrolling interests): the fundamentals table
    # uses it only for companies that never report the main tag; labels use it only in a FILING without the main tag
    # (labels.usable_facts), so a printed "Total equity" row is never labelled StockholdersEquity next to a parent-equity
    # row (decided 2026-10-30).
    if not keep_all_tags:
        has_main = set(df.loc[~df["tag"].isin(DIFFERENT_QUANTITY_TAGS), "concept"])
        df = df[~(df["tag"].isin(DIFFERENT_QUANTITY_TAGS) & df["concept"].isin(has_main))]
    key = ["concept", "start", "end", "accn"] + (["val"] if keep_all_tags else [])
    df = (df.sort_values(["concept", "start", "end", "accn", "pref"], na_position="first")
            .drop_duplicates(key).drop(columns=["pref"]))
    df["unit"] = df["concept"].map(UNIT_OF).fillna("USD")
    df["duration_days"] = (pd.to_datetime(df["end"]) - pd.to_datetime(df["start"])).dt.days
    return df.reset_index(drop=True)


def annual_coverage(facts: pd.DataFrame) -> dict:
    """concept -> number of distinct annual (350-380 day) periods; used to screen companies."""
    a = facts[facts["duration_days"].between(350, 380)]
    return a.groupby("concept")["end"].nunique().to_dict()


def fiscal_end(end) -> pd.Timestamp:
    """The date a period end stands for. 52/53-week years that end on the Saturday nearest Dec 31 can end on Jan 1-7;
    such a period belongs to the previous year (and quarter), else two consecutive years (ending 2023-01-01 and
    2023-12-30) would get one label (decided 2026-10-30)."""
    end = pd.Timestamp(end)
    return end - pd.Timedelta(days=7) if end.month == 1 and end.day <= 7 else end


def fiscal_year(end) -> int:
    return fiscal_end(end).year


def period_label(start, end, form: str) -> str:
    """Derived from the dates only (contract section 6): FY/quarter of the period end, Jan 1-7 ends counted in the
    previous year (fiscal_end). Fiscal years ending in late January or later keep the year they end in."""
    end = pd.Timestamp(end)
    fe = fiscal_end(end)
    if start is None or pd.isna(start):
        return f"FY{fe.year}" if form == "10-K" else f"Q{(fe.month - 1) // 3 + 1} {fe.year}"
    d = (end - pd.Timestamp(start)).days
    if 350 <= d <= 380:
        return f"FY{fe.year}"
    if 80 <= d <= 100:
        return f"Q{(fe.month - 1) // 3 + 1} {fe.year}"
    if 170 <= d <= 195:
        return f"6M to {end.date()}"
    if 260 <= d <= 285:
        return f"9M to {end.date()}"
    return f"{pd.Timestamp(start).date()}..{end.date()}"


def available_from(filed, trading_days: pd.DatetimeIndex):
    """First trading day strictly after the filing date. NaT if the filing date is outside the calendar
    (before its first day or after its last), rather than silently clamping to the calendar edge."""
    f = pd.Timestamp(filed)
    if f < trading_days[0]:
        return pd.NaT
    i = trading_days.searchsorted(f, side="right")
    return trading_days[i] if i < len(trading_days) else pd.NaT


def build_fundamentals(facts: pd.DataFrame, cik, ticker, trading_days, dropped: list | None = None) -> pd.DataFrame:
    if facts.empty:
        return facts
    f = facts.rename(columns={"val": "value", "start": "period_start", "end": "period_end",
                              "accn": "accession", "filed": "filed_date"}).copy()
    f["cik"], f["ticker"] = pad_cik(cik), ticker
    # Filer XBRL errors that cannot be real: a period ending after the filing date, a start date not before the end date,
    # or a flow concept (income / cash flow) tagged at a single instant with no start date.
    # Dropped BEFORE is_first_report is computed, so the first-report logic stays consistent.
    end, filed, start = pd.to_datetime(f["period_end"]), pd.to_datetime(f["filed_date"]), pd.to_datetime(f["period_start"])
    after_filing = end > filed
    no_start = ~f["concept"].isin(INSTANT_CONCEPTS) & start.isna()
    invalid = after_filing | no_start | (start.notna() & (start >= end))
    if dropped is not None and invalid.any():
        why = ["period_end after filed_date" if a else "flow concept without period_start" if n else "period_start >= period_end"
               for a, n in zip(after_filing[invalid], no_start[invalid])]
        dropped.append(f[invalid].assign(reason=why))
    f = f[~invalid].copy()
    if f.empty:
        return f
    f["available_from"] = [available_from(d, trading_days) for d in f["filed_date"]]
    f = f.sort_values(["concept", "period_start", "period_end", "filed_date", "accession"], na_position="first")
    f["is_first_report"] = ~f.duplicated(["concept", "period_start", "period_end"], keep="first")
    f["source"], f["source_span"] = "xbrl", None
    return f[["cik", "ticker", "concept", "value", "unit", "period_start", "period_end", "duration_days",
              "form", "filed_date", "accession", "available_from", "is_first_report", "tag", "source", "source_span"]]