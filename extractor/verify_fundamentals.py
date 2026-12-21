"""Standalone verifier for fundamentals_xbrl.csv.gz (needs only pandas). Exit code 0 = all hard checks pass.

    python verify_fundamentals.py fundamentals_xbrl.csv.gz
    python verify_fundamentals.py fundamentals_xbrl.csv.gz --expect AAPL,Revenues,2024-09-28,391035000000

HARD checks must pass. WARN checks are reported (known data quirks) but do not fail the run.
--expect TICKER,concept,period_end,value  checks a value you looked up in the real filing (repeatable).
"""
import argparse
import sys

import pandas as pd

CONCEPTS = {
    "Revenues", "CostOfRevenue", "GrossProfit", "ResearchAndDevelopmentExpense", "SellingGeneralAndAdministrativeExpense",
    "OperatingIncomeLoss", "IncomeTaxExpenseBenefit", "NetIncomeLoss", "EarningsPerShareBasic", "EarningsPerShareDiluted",
    "WeightedAverageNumberOfDilutedSharesOutstanding", "Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent",
    "StockholdersEquity", "LiabilitiesAndStockholdersEquity", "CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent",
    "NetCashProvidedByUsedInOperatingActivities", "NetCashProvidedByUsedInInvestingActivities",
    "PaymentsToAcquirePropertyPlantAndEquipment"}
INSTANT = {"Assets", "AssetsCurrent", "Liabilities", "LiabilitiesCurrent", "StockholdersEquity",
           "LiabilitiesAndStockholdersEquity", "CashAndCashEquivalentsAtCarryingValue", "LongTermDebtNoncurrent"}
UNIT = {"EarningsPerShareBasic": "USD/shares", "EarningsPerShareDiluted": "USD/shares",
        "WeightedAverageNumberOfDilutedSharesOutstanding": "shares"}
COLUMNS = ["cik", "ticker", "concept", "value", "unit", "period_start", "period_end", "duration_days", "form",
           "filed_date", "accession", "available_from", "is_first_report", "source", "source_span"]
KEYS = ["cik", "concept", "ps", "period_end"]

results = []
SHOW = ["ticker", "concept", "value", "period_start", "period_end", "form", "filed_date", "accession"]
def check(name, ok, detail="", hard=True, bad=None):
    """bad: DataFrame of offending rows, printed (first 8) when the check does not pass."""
    results.append((name, ok, hard))
    print(f"{'PASS' if ok else ('FAIL' if hard else 'WARN')}  {name}" + (f"  [{detail}]" if detail else ""))
    if not ok and bad is not None and len(bad):
        cols = [c for c in SHOW if c in bad.columns]
        print("      offending rows (first 8):\n" + "\n".join("      " + l for l in bad[cols].head(8).to_string(index=False).splitlines()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--expect", action="append", default=[])
    a = ap.parse_args()
    df = pd.read_csv(a.path, dtype={"cik": str, "period_start": str},
                     parse_dates=["period_end", "filed_date", "available_from"])
    print(f"{len(df):,} rows, {df['cik'].nunique()} companies\n")

    missing = [c for c in COLUMNS if c not in df.columns]
    check("all required columns present", not missing, f"missing {missing}" if missing else "")
    if missing:
        sys.exit(1)

    required = ["cik", "ticker", "concept", "value", "unit", "period_end", "form", "filed_date", "accession", "available_from", "is_first_report"]
    nn = df[required].isna().sum()
    check("no nulls in key columns", nn.sum() == 0, str(nn[nn > 0].to_dict()) if nn.sum() else "")
    check("concepts are exactly from the 22-concept list", set(df["concept"]) <= CONCEPTS, str(set(df["concept"]) - CONCEPTS))
    check("forms are only 10-K / 10-Q", set(df["form"]) <= {"10-K", "10-Q"}, str(set(df["form"]) - {"10-K", "10-Q"}))
    bad_unit = df[df["unit"] != df["concept"].map(UNIT).fillna("USD")]
    check("units: EPS=USD/shares, share count=shares, rest=USD", bad_unit.empty, f"{len(bad_unit)} rows")

    df["ps"] = df["period_start"].fillna("")
    check("no duplicate (company, concept, period, filing) rows", not df.duplicated(KEYS + ["accession"]).any(),
          f"{df.duplicated(KEYS + ['accession']).sum()} duplicates")

    # point-in-time invariants
    gap = (df["available_from"] - df["filed_date"]).dt.days
    check("available_from is strictly after filed_date", (gap >= 1).all(), f"{(gap < 1).sum()} violations")
    check("available_from is within 6 days of filed_date (no calendar-edge clamping)", (gap <= 6).all(), f"max gap {gap.max()}")
    check("available_from is a weekday", (df["available_from"].dt.dayofweek < 5).all())
    late = df[df["period_end"] > df["filed_date"]]
    check("no filing reports a period that ends after its filing date", late.empty, f"{len(late)} rows", bad=late)

    # period structure
    inst = df["concept"].isin(INSTANT)
    wrong = df[(inst & df["period_start"].notna()) | (~inst & df["period_start"].isna())]
    check("balance-sheet concepts have no period_start; flow concepts always have one", wrong.empty,
          f"{len(wrong)} rows; by concept {wrong['concept'].value_counts().head(5).to_dict()}" if len(wrong) else "", bad=wrong)
    flow = df[~inst]
    dur = (flow["period_end"] - pd.to_datetime(flow["period_start"])).dt.days
    check("duration_days matches the dates", (dur == flow["duration_days"]).all(), f"{(dur != flow['duration_days']).sum()} mismatches",
          bad=flow[dur != flow["duration_days"]])
    check("period_start is before period_end", (dur > 0).all(), f"{(~(dur > 0)).sum()} rows", bad=flow[~(dur > 0)])

    # first-report logic
    g = df.groupby(KEYS)
    nfirst = g["is_first_report"].sum()
    check("exactly one is_first_report per (company, concept, period)", (nfirst == 1).all(), f"{(nfirst != 1).sum()} groups")
    first_date = df[df["is_first_report"]].groupby(KEYS)["filed_date"].min()
    check("is_first_report is the earliest filing of the period", (first_date == g["filed_date"].min().reindex(first_date.index)).all())

    # accounting identities (known quirks -> WARN only)
    piv = df[df["concept"].isin(["Assets", "LiabilitiesAndStockholdersEquity"])].pivot_table(
        index=["cik", "period_end", "accession"], columns="concept", values="value", aggfunc="first").dropna()
    if len(piv):
        bad = ((piv["Assets"] - piv["LiabilitiesAndStockholdersEquity"]).abs() > 1).mean()
        check("identity: Assets == Liabilities + Equity (same filing)", bad < 0.01, f"{bad:.2%} of {len(piv):,} balance sheets differ", hard=False)
    piv = df[df["concept"].isin(["Revenues", "CostOfRevenue", "GrossProfit"])].pivot_table(
        index=["cik", "period_start", "period_end", "accession"], columns="concept", values="value", aggfunc="first").dropna()
    if len(piv):
        bad = ((piv["Revenues"] - piv["CostOfRevenue"] - piv["GrossProfit"]).abs() > 0.005 * piv["Revenues"].abs()).mean()
        check("identity: Revenues - CostOfRevenue == GrossProfit (within 0.5%)", bad < 0.05, f"{bad:.2%} of {len(piv):,} income statements differ", hard=False)

    # known-answer spot checks the user looked up in real filings
    for e in a.expect:
        t, c, d, v = e.split(",")
        hit = df[(df["ticker"] == t) & (df["concept"] == c) & (df["period_end"] == pd.Timestamp(d)) & df["is_first_report"]]
        check(f"expected {t} {c} {d} = {float(v):,.0f}", len(hit) > 0 and (hit["value"] - float(v)).abs().min() <= 0.5,
              f"found {sorted(set(hit['value']))[:3]}")

    hard_fail = [n for n, ok, hard in results if not ok and hard]
    print(f"\n{'ALL HARD CHECKS PASSED' if not hard_fail else 'FAILED: ' + '; '.join(hard_fail)}")
    sys.exit(1 if hard_fail else 0)


if __name__ == "__main__":
    main()