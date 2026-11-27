"""Point-in-time fundamentals (Arpita's table, the design notes section 7) and the prices of its
companies, for the fundamental strategy templates.

``data/fundamentals/fundamentals_xbrl.csv.gz``: one row per reported fact (``ticker``,
``concept``, ``value``, ``period_end``, ``filed_date``, ``available_from`` = the first
trading day the fact could be traded on, ``is_first_report`` = first time that period's value
was reported, later rows are restatements). Built from SEC XBRL company facts for ~250
companies with continuous 2011-2025 price history: a list of survivors (documented, as for
``LARGE_CAPS_2005``: clean controls understate any survivorship effect).

Prices for these companies are downloaded once with
``python scripts/download_prices.py --fundamentals`` into
``data/cache/prices/fundamentals-v1.parquet`` (gitignored), in the format of
``universe-v1.parquet``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FUNDAMENTALS_PATH = ROOT / "data" / "fundamentals" / "fundamentals_xbrl.csv.gz"
FUND_PRICES_PATH = ROOT / "data" / "cache" / "prices" / "fundamentals-v1.parquet"
FUND_DATA_START = "2009-01-01"  # XBRL facts start in 2009; strategies start in 2011

# The companies the fundamental templates trade: median daily dollar volume >= $1M and median
# price >= $2 over 2009-2010 (unadjusted), i.e. before any strategy starts (2011), so the
# filter uses no later data. It drops micro-caps whose prices are mostly noise (e.g. days of
# +-50% moves and no volume). Recomputed by ``liquid_tickers`` (a test checks it matches).
LIQUID_MIN_DOLLAR_VOLUME, LIQUID_MIN_PRICE, LIQUID_BEFORE = 1e6, 2.0, "2011-01-01"
LIQUID_2010 = (
    "AAPL", "ACCO", "ACM", "ADM", "ADSK", "AEO", "ALB", "ALKS", "ALV", "AMAT", "AMKR", "AMN",
    "ARAY", "AWI", "AXON", "AZO", "AZZ", "BALL", "BBWI", "BBY", "BCPC", "BGS", "BIO", "BKE",
    "BMI", "BWA", "CAG", "CALY", "CENX", "CHD", "COLM", "COR", "CRM", "CRMT", "CRS", "CSCO",
    "CTAS", "CVLT", "CVS", "DAKT", "DCH", "DECK", "DHR", "DIOD", "DLTR", "DLX", "EBS", "ETD",
    "FAST", "FCEL", "FELE", "FORM", "FOSL", "FSLR", "FSS", "FUL", "G", "GAP", "GIC", "GILD",
    "GIS", "GNRC", "GRMN", "GWW", "HAIN", "HLIO", "HLIT", "HNI", "HOG", "HOS", "HURN", "IART",
    "IBM", "INGR", "INSG", "INVX", "IRDM", "ITRI", "JAKK", "JAZZ", "JBTM", "KO", "KOP", "KOPN",
    "LCII", "LNG", "LOGI", "LOW", "LULU", "LYB", "MANH", "MATV", "MDLZ", "MELI", "MGRC",
    "MIDD", "MKC", "MO", "MOD", "MOV", "MSFT", "MTD", "MTRN", "MTX", "MYRG", "NDSN", "NEOG",
    "NOV", "NSIT", "NTGR", "NVEC", "NWPX", "OMCL", "OPCH", "ORLY", "OSPN", "OXM", "PBI",
    "PEGA", "PG", "PII", "PNR", "POOL", "PPG", "PVH", "QUAD", "RAIL", "RCL", "RGP", "ROP",
    "SAH", "SCSC", "SHW", "SIGA", "SMG", "SMTC", "SNX", "SSNC", "STLD", "STX", "SXT", "TECH",
    "THRM", "TISI", "TITN", "TKR", "TPR", "TREX", "TSN", "UEIC", "USNA", "UTHR", "VC", "VRA",
    "VSH", "WKC", "WLK", "WLY", "WMT", "WSO", "XRAY", "ZBH", "ZUMZ",
)  # fmt: skip


@lru_cache(maxsize=2)
def _read(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"cik": str, "accession": str})
    for col in ("period_start", "period_end", "filed_date", "available_from"):
        df[col] = pd.to_datetime(df[col])
    return df


def load_fundamentals(path: str | Path = FUNDAMENTALS_PATH) -> pd.DataFrame:
    """The fact table (a copy; dates parsed)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found (Arpita's fundamentals table)")
    return _read(str(path)).copy()


def fundamentals_tickers(path: str | Path = FUNDAMENTALS_PATH) -> list[str]:
    return sorted(load_fundamentals(path)["ticker"].astype(str).unique())


def load_fund_prices(path: str | Path = FUND_PRICES_PATH) -> pd.DataFrame:
    """Prices of the fundamentals companies (run ``scripts/download_prices.py
    --fundamentals`` first)."""
    from auditor.types import validate_prices

    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run `python scripts/download_prices.py --fundamentals`"
        )
    prices = pd.read_parquet(path)
    validate_prices(prices)
    return prices


def liquid_tickers(prices: pd.DataFrame | None = None) -> list[str]:
    """The ``LIQUID_2010`` rule recomputed from the prices (default: the downloaded file)."""
    p = load_fund_prices() if prices is None else prices
    pre = p[p.index.get_level_values("date") < pd.Timestamp(LIQUID_BEFORE)]
    raw = pre["close"] / pre["adj_factor"]
    dollar = (raw * pre["volume"]).groupby(level="ticker").median()
    price = raw.groupby(level="ticker").median()
    keep = (dollar >= LIQUID_MIN_DOLLAR_VOLUME) & (price >= LIQUID_MIN_PRICE)
    return sorted(str(t) for t in keep[keep].index)
