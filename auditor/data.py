"""Daily price data in the section 6.1 format: (date, ticker) MultiIndex, columns OHLCV.

Adjustment (one setting for all OHLC columns, context.md section 7):
Yahoo's raw ``Close``/``Open``/``High``/``Low`` are split-adjusted but not dividend-adjusted,
and ``Adj Close`` is split- and dividend-adjusted. With ``adjustment="total_return"`` (the
default) every OHLC column is multiplied by the same daily factor ``Adj Close / Close``, so
close-to-close returns include dividends and intraday ratios (used by the spread estimators)
are unchanged. ``"split_only"`` keeps Yahoo's split-adjusted prices as they are. We download
with ``auto_adjust=False`` and adjust ourselves so the result does not depend on yfinance's
changing defaults.

A column ``adj_factor`` (Adj Close / Close; 1.0 for ``"split_only"``) is kept, so
``close / adj_factor`` is the split-adjusted, dividend-unadjusted close and
``close / adj_factor * volume`` the dollar volume actually traded (used by the cost model).

Missing data is never dropped silently: rows with a missing or non-positive OHLC value, or a
missing/negative volume, are removed (a missing bar is a missing row, section 6.1), counted
per ticker and logged; counts are kept in ``prices.attrs["dropped_rows"]``. Bars whose open or
close lies outside [low, high] (rounding after adjustment) get high/low widened to enclose
them; those rows are listed in ``prices.attrs["ohlc_widened"]``.
"""

from __future__ import annotations

import hashlib
import json
import logging
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from auditor.types import PRICE_COLUMNS, validate_prices

log = logging.getLogger(__name__)

Adjustment = Literal["total_return", "split_only"]
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "data" / "cache" / "prices"
_YF_FIELDS = {"Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}


def from_yfinance_frame(raw: pd.DataFrame, adjustment: Adjustment = "total_return") -> pd.DataFrame:
    """Convert ``yf.download(..., auto_adjust=False)`` output (columns: (field, ticker)) to the
    section 6.1 format."""
    if adjustment not in ("total_return", "split_only"):
        raise ValueError(f"unknown adjustment {adjustment!r}")
    if not isinstance(raw.columns, pd.MultiIndex):
        raise ValueError("expected (field, ticker) MultiIndex columns from yf.download")
    if raw.empty:
        raise ValueError("yfinance returned no rows (network blocked or bad tickers?)")
    missing_fields = [
        f for f in [*_YF_FIELDS, "Adj Close"] if f not in raw.columns.get_level_values(0)
    ]
    if missing_fields:
        raise ValueError(f"yfinance frame lacks {missing_fields}; call with auto_adjust=False")

    dates = pd.DatetimeIndex(raw.index)
    if dates.tz is not None:
        dates = dates.tz_localize(None)
    raw = raw.set_axis(dates.normalize().rename("date"), axis=0)

    frames = []
    for ticker in sorted(set(raw.columns.get_level_values(1))):
        f = pd.DataFrame({new: raw[(old, ticker)] for old, new in _YF_FIELDS.items()}).astype(float)
        if adjustment == "total_return":
            factor = raw[("Adj Close", ticker)].astype(float) / raw[("Close", ticker)].astype(float)
            for col in ("open", "high", "low", "close"):
                f[col] = f[col] * factor
            # kept so dollar volume can use split-adjusted (not dividend-adjusted) prices:
            # close / adj_factor * volume is the dollar volume actually traded
            f["adj_factor"] = factor
        else:
            f["adj_factor"] = 1.0
        f["ticker"] = ticker
        frames.append(f)
    out = pd.concat(frames).set_index("ticker", append=True)
    out.index = out.index.set_names(["date", "ticker"])
    return _clean(out)


def _clean(prices: pd.DataFrame) -> pd.DataFrame:
    prices = prices.sort_index()
    vals = prices[list(PRICE_COLUMNS)].to_numpy(dtype=float)
    bad = ~np.isfinite(vals).all(axis=1) | (vals[:, :4] <= 0).any(axis=1) | (vals[:, 4] < 0)
    bad = pd.Series(bad, index=prices.index)
    dropped = {t: int(n) for t, n in bad.groupby(level="ticker").sum().items() if n}
    if dropped:
        log.warning("dropping rows with missing/invalid OHLCV: %s", dropped)
    prices = prices.loc[~bad.to_numpy()].copy()
    # OHLC ranges after adjustment can be off by rounding; widen high/low to enclose open/close
    # rather than dropping the bar, and report how often it happened.
    hi = prices[["open", "high", "close"]].max(axis=1)
    lo = prices[["open", "low", "close"]].min(axis=1)
    mask = ((hi != prices["high"]) | (lo != prices["low"])).to_numpy()
    widened = [f"{d.date()}|{t}" for d, t in prices.index[mask]]
    if widened:
        log.warning("%d rows had open/close outside [low, high]; range widened", len(widened))
    prices["high"], prices["low"] = hi, lo
    prices.attrs["dropped_rows"] = dropped
    prices.attrs["ohlc_widened"] = widened
    validate_prices(prices)
    return prices


def _cache_key(tickers: Sequence[str], start: str, end: str, adjustment: str) -> str:
    blob = json.dumps([sorted(tickers), start, end, adjustment])
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def load_prices(
    tickers: Sequence[str],
    start: str,
    end: str,
    adjustment: Adjustment = "total_return",
    cache_dir: str | Path | None = DEFAULT_CACHE,
    refresh: bool = False,
) -> pd.DataFrame:
    """Daily US stock/ETF bars from yfinance, cached as parquet (``end`` is exclusive).

    Back-adjusted prices change when new dividends are paid, so the cache records when it was
    downloaded; pass ``refresh=True`` to re-download.
    """
    tickers = sorted(set(tickers))
    path = meta_path = None
    if cache_dir is not None:
        key = _cache_key(tickers, start, end, adjustment)
        path = Path(cache_dir) / f"{key}.parquet"
        meta_path = path.with_suffix(".json")
        if path.exists() and not refresh:
            prices = pd.read_parquet(path)
            prices.attrs.update(json.loads(meta_path.read_text()))
            validate_prices(prices)
            return prices

    import yfinance as yf  # optional dependency: pip install -e ".[auditor]"

    raw = yf.download(
        tickers, start=start, end=end, auto_adjust=False, actions=False,
        progress=False, group_by="column", multi_level_index=True,
    )  # fmt: skip
    prices = from_yfinance_frame(raw, adjustment)
    missing = sorted(set(tickers) - set(prices.index.get_level_values("ticker")))
    if missing:
        log.warning("no data for tickers %s", missing)
    meta = {
        "source": "yfinance",
        "yfinance_version": yf.__version__,
        "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tickers": tickers,
        "missing_tickers": missing,
        "start": start,
        "end": end,
        "adjustment": adjustment,
        "dropped_rows": prices.attrs["dropped_rows"],
        "ohlc_widened": prices.attrs["ohlc_widened"],
    }
    prices.attrs.update(meta)
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        prices.to_parquet(path)
        meta_path.write_text(json.dumps(meta, indent=2))
    return prices


def synthetic_prices(
    tickers: Sequence[str] = ("AAA", "BBB", "CCC"),
    n_days: int = 500,
    start: str = "2015-01-02",
    seed: int = 0,
    drift: float = 0.0003,
    vol: float = 0.015,
    overnight_share: float = 0.3,
) -> pd.DataFrame:
    """Random-walk OHLCV bars for tests and offline development (no network needed).

    Close-to-close log returns are normal; ``overnight_share`` of the variance falls
    overnight (close -> open). High/low enclose open and close.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start, periods=n_days)
    frames = []
    for i, t in enumerate(tickers):
        s_on, s_id = vol * np.sqrt(overnight_share), vol * np.sqrt(1 - overnight_share)
        on = rng.normal(drift * overnight_share, s_on, n_days)
        intra = rng.normal(drift * (1 - overnight_share), s_id, n_days)
        on[0] = 0.0
        log_close = np.log(20.0 + 10.0 * i) + np.cumsum(on + intra)
        close = np.exp(log_close)
        open_ = np.exp(log_close - intra)
        high = np.maximum(open_, close) * np.exp(np.abs(rng.normal(0, vol / 3, n_days)))
        low = np.minimum(open_, close) * np.exp(-np.abs(rng.normal(0, vol / 3, n_days)))
        volume = rng.integers(100_000, 5_000_000, n_days).astype(float)
        frames.append(
            pd.DataFrame(
                {"date": dates, "ticker": t, "open": open_, "high": high, "low": low,
                 "close": close, "volume": volume}
            )
        )  # fmt: skip
    prices = pd.concat(frames).set_index(["date", "ticker"]).sort_index()
    prices.attrs = {"source": "synthetic", "seed": seed, "dropped_rows": {}}
    validate_prices(prices)
    return prices
