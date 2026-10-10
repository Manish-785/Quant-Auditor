"""Fetch the daily bars real notebooks asked for and the sandbox did not have.

    python scripts/fetch_notebook_data.py                     # symbols listed in the report
    python scripts/fetch_notebook_data.py --symbols AXP TGT F  # or name them

Reads the ``data_requests`` column of ``report/tables/notebook_feasibility.csv`` (written by
``scripts/notebook_feasibility.py``), downloads each requested symbol's full daily history
from Yahoo Finance (``auto_adjust=False``) and writes ``data/cache/notebook_data/<SYM>.csv``
in the store format of :mod:`auditor.sandbox.data` (open..close split-adjusted, adj_close
also dividend-adjusted, volume). Needs internet access to Yahoo (blocked in the cloud
workspace; run it on your own machine). Requests for intraday bars or other sources are
listed, not fetched.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.sandbox.data import FETCHED_DIR, STORE_DIR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "tables" / "notebook_feasibility.csv"


def requested_symbols(report: Path = REPORT) -> tuple[list[str], list[dict]]:
    symbols, other = set(), []
    for cell in pd.read_csv(report)["data_requests"].dropna():
        for req in json.loads(cell):
            if req.get("kind") == "symbol":
                symbols.add(str(req["symbol"]).upper())
            else:
                other.append(req)
    return sorted(symbols), other


def fetch(symbol: str) -> pd.DataFrame | None:
    import yfinance as yf

    raw = yf.download(symbol, period="max", auto_adjust=False, progress=False,
                      multi_level_index=False)  # fmt: skip
    if raw is None or raw.empty:
        return None
    out = pd.DataFrame({
        "open": raw["Open"], "high": raw["High"], "low": raw["Low"], "close": raw["Close"],
        "adj_close": raw["Adj Close"], "volume": raw["Volume"],
    }).dropna()  # fmt: skip
    out.index = pd.DatetimeIndex(out.index).tz_localize(None).normalize().rename("date")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", nargs="*", default=None)
    args = ap.parse_args()
    if args.symbols:
        symbols, other = [s.upper() for s in args.symbols], []
    else:
        symbols, other = requested_symbols()
    have = {p.stem for d in (STORE_DIR, FETCHED_DIR) if d.exists() for p in d.glob("*.csv")}
    FETCHED_DIR.mkdir(parents=True, exist_ok=True)
    for sym in symbols:
        if sym in have:
            print(f"{sym}: already in the store")
            continue
        df = fetch(sym)
        if df is None:
            print(f"{sym}: Yahoo returned nothing (delisted or another venue's ticker?)")
            continue
        df.to_csv(FETCHED_DIR / f"{sym}.csv")
        print(f"{sym}: {len(df)} days {df.index[0].date()} .. {df.index[-1].date()}")
    for req in other:
        print("not fetched (not daily Yahoo bars):", req)


if __name__ == "__main__":
    main()
