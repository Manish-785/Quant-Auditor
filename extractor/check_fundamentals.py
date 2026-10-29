"""Sanity-check data/fundamentals/fundamentals_xbrl.csv.gz before handing it to Manish (no network)."""
import pandas as pd

from common import CONCEPTS, DATA


def main():
    df = pd.read_csv(DATA / "fundamentals" / "fundamentals_xbrl.csv.gz", dtype={"cik": str},
                     parse_dates=["filed_date", "available_from", "period_end"])
    print(f"{len(df):,} rows | {df['cik'].nunique()} companies | {df['concept'].nunique()}/22 concepts | "
          f"filed {df['filed_date'].min().date()} .. {df['filed_date'].max().date()}")

    ok = df.dropna(subset=["available_from"])
    gap = (ok["available_from"] - ok["filed_date"]).dt.days
    print(f"\n[point-in-time] available_from - filed_date (days): min {gap.min()}, median {gap.median()}, max {gap.max()}; "
          f"rows where available_from <= filed_date: {(gap <= 0).sum()}  (must be 0)")
    print(f"rows where the gap is > 6 days (calendar-edge problem if > 0): {(gap > 6).sum()}  (should be 0)")
    print(f"rows with no available_from: {df['available_from'].isna().sum():,} "
          f"(all filed after the price calendar ended: {df[df['available_from'].isna()]['filed_date'].min().date() if df['available_from'].isna().any() else '-'} on)")

    key = ["cik", "concept", "period_start", "period_end", "accession"]
    print(f"[duplicates] repeated (company, concept, period, filing) rows: {df.duplicated(key).sum()}  (must be 0)")

    k10 = df[(df["form"] == "10-K") & df["is_first_report"]]
    per = k10.groupby(["cik", "concept"])["period_end"].nunique().unstack().reindex(columns=CONCEPTS)
    print("\n[coverage] median number of distinct 10-K periods per company, by concept (15 = every year 2011-2025):")
    print(per.median().round(0).to_string())
    print("companies with NO data for: " + ", ".join(f"{c} ({int(per[c].isna().sum())})" for c in CONCEPTS if per[c].isna().sum() > 0))

    g = df.groupby(["cik", "concept", "period_start", "period_end"], dropna=False)["value"].agg(["first", "min", "max", "nunique"])
    multi = g[g["nunique"] > 1].copy()
    print(f"\n[restatements] periods whose value differs between filings: {len(multi):,} of {len(g):,} ({len(multi)/len(g):.1%})")
    print("   NOTE: not all are accounting restatements. Stock splits restate EPS and share counts, and recasts "
          "(discontinued ops, segment changes) change income-statement lines.")
    multi["rel_change"] = (multi[["min", "max"]].sub(multi["first"], axis=0).abs().max(axis=1) / multi["first"].abs()).replace([float("inf")], float("nan"))
    tot = g.groupby(level="concept").size()
    by = multi.groupby(level="concept").agg(n=("first", "size"), median_rel_change=("rel_change", "median"))
    by["share_of_periods"] = (by["n"] / tot.reindex(by.index)).round(3)
    print(by.sort_values("n", ascending=False).head(10).round(3).to_string())

    print("\n[spot-check these against the filings / Google Finance] annual Revenues, first reported:")
    rev = k10[(k10["concept"] == "Revenues") & k10["duration_days"].between(350, 380)]
    tick = rev["ticker"].drop_duplicates()
    for t in tick.sample(min(3, len(tick)), random_state=1):
        r = rev[rev["ticker"] == t].sort_values("period_end").tail(3)
        print(t, [(str(d.date()), f"{v:,.0f}") for d, v in zip(r["period_end"], r["value"])])


if __name__ == "__main__":
    main()