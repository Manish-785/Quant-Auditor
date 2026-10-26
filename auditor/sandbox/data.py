"""The local market-data store the sandbox's data stand-in serves (see
:mod:`auditor.sandbox.datashim`).

One CSV per symbol (``<SYMBOL>.csv``: date, open, high, low, close, adj_close, volume) in
Yahoo's own convention, because that is what notebooks expect: ``open..close``
split-adjusted but not dividend-adjusted, ``adj_close`` split- and dividend-adjusted,
``volume`` split-adjusted. Two stores are searched in order:

* ``data/cache/notebook_store/`` built from our price cache (77 universe tickers,
  2005-2025) by :func:`build_store`;
* ``data/cache/notebook_store_fundamentals/`` built from the fundamentals companies' prices
  (``scripts/download_prices.py --fundamentals``), when present;
* ``data/cache/notebook_data/`` filled by ``scripts/fetch_notebook_data.py`` with whatever
  the notebooks asked for and the sandbox did not have (run it where Yahoo is reachable).
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
STORE_DIR = ROOT / "data" / "cache" / "notebook_store"
FUND_STORE_DIR = ROOT / "data" / "cache" / "notebook_store_fundamentals"
FETCHED_DIR = ROOT / "data" / "cache" / "notebook_data"
STORE_COLUMNS = ("open", "high", "low", "close", "adj_close", "volume")


def yahoo_frame(g: pd.DataFrame) -> pd.DataFrame:
    """One ticker of our price format (total-return adjusted OHLC, ``adj_factor``) back in
    Yahoo's columns."""
    f = g["adj_factor"]
    out = pd.DataFrame(
        {
            "open": g["open"] / f,
            "high": g["high"] / f,
            "low": g["low"] / f,
            "close": g["close"] / f,
            "adj_close": g["close"],
            "volume": g["volume"],
        }
    )
    out.index = pd.DatetimeIndex(out.index, name="date")
    return out


def build_store(prices: pd.DataFrame, out_dir: str | Path = STORE_DIR) -> list[str]:
    """Write one CSV per ticker of ``prices`` (section 6.1 format with ``adj_factor``)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for ticker, g in prices.groupby(level="ticker"):
        yahoo_frame(g.droplevel("ticker")).to_csv(out_dir / f"{str(ticker).upper()}.csv")
        written.append(str(ticker))
    return written


def _build_once(store: Path, source: Path, load) -> None:
    """Build ``store`` from the price file ``source`` on first use, in a temporary directory
    renamed into place, so parallel workers (processes or threads, which share a PID) never
    see a half-written store."""
    if store.exists() or not source.exists():
        return
    store.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{store.name}.", dir=store.parent))
    build_store(load(), tmp)
    try:
        tmp.rename(store)
    except OSError:  # another process finished first
        shutil.rmtree(tmp, ignore_errors=True)


def default_stores() -> list[str]:
    """The store directories that exist, in search order: the template universe, the
    fundamentals companies (if their prices were downloaded), fetched notebook data. The
    built stores are made on first use (:func:`_build_once`)."""
    from auditor.fundamentals import FUND_PRICES_PATH, load_fund_prices
    from auditor.universe import UNIVERSE_PATH, load_universe_prices

    _build_once(STORE_DIR, UNIVERSE_PATH, load_universe_prices)
    _build_once(FUND_STORE_DIR, FUND_PRICES_PATH, load_fund_prices)
    return [str(d) for d in (STORE_DIR, FUND_STORE_DIR, FETCHED_DIR) if d.exists()]
