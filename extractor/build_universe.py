"""Step 1: pick ~250 non-financial US-listed companies with continuous 2011-2025 price history
and usable XBRL, assign company splits. Writes data/extractor/companies.csv and data/spy_dates.csv.

    SEC_USER_AGENT="Name email@x.com" python build_universe.py
"""
import re

import numpy as np
import pandas as pd

from common import (DATA, FINANCIAL_SIC, N_COMPANIES, SEED, SEC, SPLIT_COUNTS, list_filings, pad_cik)
from xbrl import annual_coverage, extract_facts

MIN_CONCEPTS, MIN_YEARS = 12, 8       # >=12 of the 22 concepts, each with >=8 annual periods
MIN_10K = 12                          # 10-Ks filed 2012 onward


def price_ok(close: pd.Series, ref_index: pd.DatetimeIndex, min_cov: float = 0.995) -> bool:
    """Continuous 2011-2025: starts by 2011-01-10, still trading at end of 2025, >=99.5% of SPY's days present."""
    c = close.dropna()
    if c.empty or c.index[0] > pd.Timestamp("2011-01-10") or c.index[-1] < pd.Timestamp("2025-12-24"):
        return False
    ref = ref_index[(ref_index >= "2011-01-03") & (ref_index <= "2025-12-31")]
    return close.reindex(ref).notna().mean() >= min_cov


def download_close(tickers: list) -> pd.DataFrame:
    import yfinance as yf
    df = yf.download([t.replace(".", "-") for t in tickers], start="2010-12-01", end="2026-01-05",
                     auto_adjust=True, progress=False, threads=True)["Close"]
    if isinstance(df, pd.Series):
        df = df.to_frame(tickers[0].replace(".", "-"))
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df.columns = [c.replace("-", ".") for c in df.columns]
    return df


def assign_splits(ciks: list) -> dict:
    rng = np.random.default_rng(SEED)
    order = list(rng.permutation(ciks))
    out, i = {}, 0
    for name, n in SPLIT_COUNTS.items():
        for c in order[i:i + n]:
            out[c] = name
        i += n
    return out


def main():
    sec = SEC()
    out_dir = DATA / "extractor"
    out_dir.mkdir(parents=True, exist_ok=True)

    spy = download_close(["SPY"])["SPY"].dropna()
    spy.index.to_series().to_csv(DATA / "spy_dates.csv", index=False, header=["date"])
    ref = spy.index

    j = sec.json("https://www.sec.gov/files/company_tickers_exchange.json")
    cand = pd.DataFrame(j["data"], columns=j["fields"])
    cand = cand[cand["exchange"].isin(["Nasdaq", "NYSE"])].drop_duplicates("cik")
    cand = cand[cand["ticker"].str.fullmatch(r"[A-Z]{1,5}(\.[A-Z])?")]
    cand = cand[~cand["name"].str.contains(r"\b(?:ETF|ETN|FUND)\b", case=False, regex=True)]
    cand = cand.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    print(f"{len(cand)} candidate listings")

    keep, rejected = [], {"price": 0, "financial/no 10-K": 0, "xbrl coverage": 0}
    for i in range(0, len(cand), 150):
        batch = cand.iloc[i:i + 150]
        close = download_close(list(batch["ticker"]))
        for _, r in batch.iterrows():
            if len(keep) >= N_COMPANIES:
                break
            if r["ticker"] not in close or not price_ok(close[r["ticker"]], ref):
                rejected["price"] += 1
                continue
            try:
                fl = list_filings(sec, r["cik"])
                sic = fl.attrs["sic"]
                n10k = ((fl["form"] == "10-K") & (fl["filed_date"] >= "2012-01-01")).sum()
                if sic is None or sic in FINANCIAL_SIC or n10k < MIN_10K:
                    rejected["financial/no 10-K"] += 1
                    continue
                facts = extract_facts(sec.json(f"https://data.sec.gov/api/xbrl/companyfacts/CIK{pad_cik(r['cik'])}.json"))
                cov = annual_coverage(facts)
                if sum(v >= MIN_YEARS for v in cov.values()) < MIN_CONCEPTS:
                    rejected["xbrl coverage"] += 1
                    continue
            except FileNotFoundError:
                rejected["xbrl coverage"] += 1
                continue
            keep.append({"cik": pad_cik(r["cik"]), "ticker": r["ticker"], "name": r["name"], "exchange": r["exchange"],
                         "sic": sic, "sic_desc": fl.attrs["sic_desc"], "n_concepts_ok": sum(v >= MIN_YEARS for v in cov.values())})
        print(f"  screened {min(i + 150, len(cand))}/{len(cand)} -> kept {len(keep)}  rejected {rejected}")
        if len(keep) >= N_COMPANIES:
            break

    df = pd.DataFrame(keep)
    df["split"] = df["cik"].map(assign_splits(list(df["cik"])))
    df.to_csv(out_dir / "companies.csv", index=False)
    print(df["split"].value_counts().to_dict(), "| SIC division mix:")
    print((df["sic"] // 100).value_counts().head(10).to_dict())


if __name__ == "__main__":
    main()
