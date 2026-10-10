"""Fixed ticker lists for the strategy templates (US-listed stocks and ETFs, daily bars).

Clean cross-sectional templates trade ETF universes (ETFs are not delisted for poor
performance, so a fixed ETF list has no survivorship bias over 2005-2025) or
``LARGE_CAPS_2005``: a curated list of stocks that were large in 2005, picked by hand rather
than by a size rule (it leaves out e.g. MSFT, then among the largest, and names that later
failed or were taken over, such as Wachovia, Dell or Time Warner). It is a list of
survivors: all still trade today, a milder survivorship tilt than today's winners that we
accept and document (clean controls therefore understate the HINDSIGHT_UNIVERSE effect).
``HINDSIGHT_WINNERS`` (today's winners) is the HINDSIGHT_UNIVERSE flaw. Using stocks in clean
items too keeps "a list of stocks" from becoming a shortcut for that flaw.

Prices for every ticker here are downloaded once with ``scripts/download_prices.py`` into
``data/cache/prices/universe-v1.parquet`` (gitignored; shared via a Kaggle Dataset).
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from pathlib import Path

import numpy as np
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
# universes clean cross-sectional templates sample from
CLEAN_UNIVERSES = {**ETF_UNIVERSES, "large_caps_2005": LARGE_CAPS_2005}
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


ETF_TICKERS = tuple(
    sorted(set(SINGLE_ASSET) | set(SECTOR_ETFS) | set(COUNTRY_ETFS) | set(ASSET_CLASS_ETFS))
)


def reference_universe(tickers: Sequence[str]) -> list[str]:
    """A comparable universe chosen without hindsight, for the universe diagnostic and the
    HINDSIGHT_UNIVERSE control: same size, drawn from ``LARGE_CAPS_2005`` (stocks) or from all
    ETFs here (ETF-only lists). Deterministic in the input list, so the diagnostic on a
    flawed item reproduces exactly the universe of its clean control."""
    tickers = sorted(set(tickers))
    pool = ETF_TICKERS if set(tickers) <= set(ETF_TICKERS) else LARGE_CAPS_2005
    rng = np.random.default_rng(zlib.crc32(",".join(tickers).encode()))
    n = min(len(tickers), len(pool))
    return sorted(str(t) for t in rng.choice(sorted(pool), n, replace=False))


def load_universe_prices(path: str | Path = UNIVERSE_PATH) -> pd.DataFrame:
    """The cached universe prices (run ``python scripts/download_prices.py`` first)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run `python scripts/download_prices.py`")
    prices = pd.read_parquet(path)
    validate_prices(prices)
    return prices
