"""Fixed ticker lists for the strategy templates (US-listed stocks and ETFs, daily bars).

Clean cross-sectional templates trade ETF universes: ETFs are not delisted for poor
performance, so a fixed ETF list has no survivorship bias over 2005-2025. Stock lists below
are chosen *today*, so they carry hindsight; ``HINDSIGHT_WINNERS`` is deliberately so (it is
the HINDSIGHT_UNIVERSE flaw), and ``LARGE_CAPS_2005`` (large in 2005 and still trading) has a
milder survivorship tilt and is used for pairs only.

Prices for every ticker here are downloaded once with ``scripts/download_prices.py`` into
``data/cache/prices/universe-v1.parquet`` (gitignored; shared via a Kaggle Dataset).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from auditor.types import validate_prices

UNIVERSE_VERSION = "v1"
DATA_START, DATA_END = "2005-01-01", "2025-12-31"  # inclusive range of the cached data
UNIVERSE_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "cache"
    / "prices"
    / f"universe-{UNIVERSE_VERSION}.parquet"
)

SINGLE_ASSET = (
    "SPY", "QQQ", "IWM", "DIA", "EFA", "EEM", "TLT", "IEF", "GLD",
    "XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB",
)  # fmt: skip
SECTOR_ETFS = ("XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY")
COUNTRY_ETFS = (
    "EWA", "EWC", "EWG", "EWH", "EWJ", "EWU", "EWZ", "EWW", "EWS",
    "EWT", "EWY", "EWL", "EWQ", "EWP", "EWI", "EWD", "EWN",
)  # fmt: skip
ASSET_CLASS_ETFS = ("SPY", "IWM", "QQQ", "EFA", "EEM", "TLT", "IEF", "LQD", "GLD", "VNQ")
ETF_UNIVERSES = {
    "sectors": SECTOR_ETFS,
    "countries": COUNTRY_ETFS,
    "asset_classes": ASSET_CLASS_ETFS,
}

LARGE_CAPS_2005 = (
    "XOM", "CVX", "JNJ", "PG", "KO", "PEP", "WMT", "JPM", "BAC", "WFC", "C", "PFE", "MRK",
    "IBM", "INTC", "CSCO", "ORCL", "T", "VZ", "HD", "LOW", "MCD", "DIS", "MMM", "CAT",
    "BA", "GE", "AMGN", "MO", "UNH",
)  # fmt: skip
PAIRS = (
    ("KO", "PEP"),
    ("XOM", "CVX"),
    ("EWA", "EWC"),
    ("HD", "LOW"),
    ("JPM", "BAC"),
    ("MRK", "PFE"),
)
HINDSIGHT_WINNERS = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "NFLX", "AVGO", "AMD")

ALL_TICKERS = tuple(
    sorted(
        set(SINGLE_ASSET)
        | set(SECTOR_ETFS)
        | set(COUNTRY_ETFS)
        | set(ASSET_CLASS_ETFS)
        | set(LARGE_CAPS_2005)
        | {t for pair in PAIRS for t in pair}
        | set(HINDSIGHT_WINNERS)
    )
)


def load_universe_prices(path: str | Path = UNIVERSE_PATH) -> pd.DataFrame:
    """The cached universe prices (run ``python scripts/download_prices.py`` first)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/download_prices.py`")
    prices = pd.read_parquet(path)
    validate_prices(prices)
    return prices
