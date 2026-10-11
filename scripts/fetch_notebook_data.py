"""Fetch the daily bars real notebooks asked for and the sandbox did not have.

    python scripts/fetch_notebook_data.py                     # symbols listed in the report
    python scripts/fetch_notebook_data.py --symbols AXP TGT F  # or name them

Reads the ``data_requests`` column of ``report/tables/notebook_feasibility.csv`` (written by
``scripts/notebook_feasibility.py``), downloads each requested symbol's full daily history
from Yahoo Finance (``auto_adjust=False``) and writes ``data/cache/notebook_data/<SYM>.csv``
in the store format of :mod:`auditor.sandbox.data` (open..close split-adjusted, adj_close
also dividend-adjusted, volume). Needs internet access to Yahoo (blocked in the cloud
workspace; run it on your own machine). Requests for intraday bars or other sources are
listed, not fetched. Renamed tickers (``FB`` -> ``META``, see ``RENAMED`` in
:mod:`auditor.sandbox.datashim`) are served under the new name and not fetched. A history
that starts long after the date a notebook asked for is flagged: the ticker was probably
reused by another security.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from auditor.sandbox.data import FETCHED_DIR, STORE_DIR  # noqa: E402
from auditor.sandbox.datashim import RENAMED  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "tables" / "notebook_feasibility.csv"


def requested_symbols(report: Path = REPORT) -> tuple[dict[str, str | None], list[dict]]:
    """Requested symbols with the earliest start date asked for (None if none), and the
    requests that are not daily Yahoo bars."""
    starts: dict[str, str | None] = {}
    other = []
    for cell in pd.read_csv(report)["data_requests"].dropna():
        for req in json.loads(cell):
            if req.get("kind") != "symbol":
                other.append(req)
                continue
            sym, start = str(req["symbol"]).upper(), req.get("start")
            old = starts.get(sym)
            starts[sym] = min(x for x in (old, start) if x) if (old or start) else None
    return dict(sorted(starts.items())), other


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
    ap.add_argument("--force", action="store_true", help="download again what is stored")
    args = ap.parse_args()
    if args.symbols:
        starts, other = {s.upper(): None for s in args.symbols}, []
    else:
        starts, other = requested_symbols()
    have = {p.stem for d in (STORE_DIR, FETCHED_DIR) if d.exists() for p in d.glob("*.csv")}
    FETCHED_DIR.mkdir(parents=True, exist_ok=True)
    for sym, start in starts.items():
        if sym in RENAMED:
            print(f"{sym}: served as {RENAMED[sym]} (renamed ticker), not fetched")
            continue
        if sym in have and not args.force:
            print(f"{sym}: already in the store")
            continue
        df = fetch(sym)
        if df is None:
            print(f"{sym}: Yahoo returned nothing (delisted or another venue's ticker?)")
            continue
        df.to_csv(FETCHED_DIR / f"{sym}.csv")
        print(f"{sym}: {len(df)} days {df.index[0].date()} .. {df.index[-1].date()}")
        if start and df.index[0] > pd.Timestamp(start) + pd.Timedelta(days=365):
            print(f"  WARNING: a notebook asks for {sym} from {start}, but this history starts "
                  f"{df.index[0].date()}: probably a renamed or reused ticker; add it to "
                  "RENAMED in auditor/sandbox/datashim.py")  # fmt: skip
    for req in other:
        print("not fetched (not daily Yahoo bars):", req)


if __name__ == "__main__":
    main()
