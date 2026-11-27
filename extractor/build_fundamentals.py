"""Step 2: pull companyfacts for every company in companies.csv and build the point-in-time fundamentals table.
Output: data/fundamentals/fundamentals_xbrl.csv.gz  (schema = the design notes section 6)

    SEC_USER_AGENT="Name email@x.com" python build_fundamentals.py
"""
import pandas as pd

from common import DATA, SEC, pad_cik
from xbrl import build_fundamentals, extract_facts


def trading_days() -> pd.DatetimeIndex:
    """SPY trading days 2005 -> today (covers all filings since 2009). Falls back to the saved file."""
    p = DATA / "spy_dates.csv"
    try:
        import yfinance as yf
        idx = pd.DatetimeIndex(pd.to_datetime(yf.download("SPY", start="2005-01-01", progress=False).index)).tz_localize(None)
        if len(idx) < 4000:
            raise RuntimeError(f"only {len(idx)} days returned")
        pd.Series(idx).to_csv(p, index=False, header=["date"])
        return idx
    except Exception as e:
        print("WARNING: could not refresh the trading calendar, using saved spy_dates.csv:", repr(e)[:120])
        return pd.DatetimeIndex(pd.read_csv(p, parse_dates=["date"])["date"])


def main():
    sec = SEC()
    cos = pd.read_csv(DATA / "extractor" / "companies.csv", dtype={"cik": str})
    days = trading_days()
    print(f"trading calendar: {days[0].date()} .. {days[-1].date()} ({len(days)} days)")
    parts, dropped = [], []
    for i, r in cos.iterrows():
        cf = sec.json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{pad_cik(r['cik'])}.json")
        parts.append(build_fundamentals(extract_facts(cf), r["cik"], r["ticker"], days, dropped))
        if (i + 1) % 25 == 0:
            print(f"{i + 1}/{len(cos)}")
    out = pd.concat(parts, ignore_index=True)
    if dropped:
        d = pd.concat(dropped, ignore_index=True)
        print(f"dropped {len(d)} impossible rows (filer XBRL errors):", d["reason"].value_counts().to_dict())
    (DATA / "fundamentals").mkdir(parents=True, exist_ok=True)
    if dropped:
        d.to_csv(DATA / "fundamentals" / "fundamentals_dropped.csv", index=False)
    out.to_csv(DATA / "fundamentals" / "fundamentals_xbrl.csv.gz", index=False)
    print(len(out), "rows;", out["cik"].nunique(), "companies; first-report share:", round(out["is_first_report"].mean(), 3))
    print("rows with no available_from (filed after calendar end):", int(out["available_from"].isna().sum()))


if __name__ == "__main__":
    main()