"""Point-in-time bid-ask spread estimates (the design notes section 5.2, Layer 2).

**Which estimator to use.** On liquid US stocks and ETFs, the daily-bar estimators below
(``edge``, ``corwin_schultz``) overstate spreads by tens of bps (SPY ~35 bps vs a true spread
under 1 bp; same finding in the EDGE paper and Chen & Velikov). Use:

* ``edge_1m``: EDGE on 1-minute bars, one estimate per day (``scripts/download_minute_spreads.py``,
  2016 onwards); trailing median over the window. Accurate down to ~1 bp (simulation).
* ``vov``: volatility-over-volume, Kyle-Obizhaeva invariance as calibrated by Fong, Holden &
  Tobek: ``8.0 * sd(daily returns)^(2/3) / mean(daily dollar volume)^(1/3)``. Needs only daily
  close and volume, so it covers every year; its error is measured against ``edge_1m``.

Daily-bar estimators (kept for comparison and the report):

* EDGE (Ardia, Guidotti & Kroencke, JFE 2024) via the ``bidask`` package, *signed* output.
  (``bidask`` defaults to ``sign=False``, which returns |estimate| and so turns a negative
  estimate into a positive spread; we take the signed value and floor it at zero ourselves.)
* Corwin & Schultz (2012) high-low estimator, with the paper's overnight-return adjustment;
  negative two-day estimates are set to zero before averaging, as in the paper.

Both are trailing-window estimates per ticker, on that ticker's own bars, **then shifted one
bar**: the value on day t uses data up to day t-1 only. Zero-volume bars are excluded from
estimation. Negative estimates are floored at zero and counted; nothing is dropped silently.
Counts are in ``result.attrs``.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from auditor.types import validate_prices

log = logging.getLogger(__name__)

Estimator = Literal["edge", "corwin_schultz", "vov", "edge_1m"]
ESTIMATORS: tuple[str, ...] = ("edge", "corwin_schultz", "vov", "edge_1m")
_K = 3.0 - 2.0 * np.sqrt(2.0)
VOV_CONSTANT = 8.0  # Fong, Holden & Tobek, as used in Chen & Velikov
VOV_MIN_FRACTION = (
    0.8  # a window needs 80% valid bars (one zero-volume day must not blank 2 months)
)
EDGE_1M_DIR = Path(__file__).resolve().parents[2] / "data" / "cache" / "spreads" / "edge_1m"


def edge_spread(ohlc: pd.DataFrame, window: int) -> pd.Series:
    """Signed EDGE full-spread estimate on day t from the ``window`` bars ending at t."""
    from bidask import edge_rolling

    return edge_rolling(
        ohlc[["open", "high", "low", "close"]], window=window, sign=True, min_periods=window
    )


def corwin_schultz_spread(ohlc: pd.DataFrame, window: int) -> tuple[pd.Series, int]:
    """Corwin-Schultz full-spread estimate on day t (mean of the two-day estimates over the
    ``window`` bars ending at t) and the number of negative two-day estimates set to zero."""
    h, lo, c = np.log(ohlc["high"]), np.log(ohlc["low"]), np.log(ohlc["close"])
    c_prev = c.shift(1)
    # overnight adjustment: shift day t's range by any gap against the previous close
    gap_up = (lo - c_prev).clip(lower=0)
    gap_down = (c_prev - h).clip(lower=0)
    h_t, l_t = h - gap_up + gap_down, lo - gap_up + gap_down
    h_prev, l_prev = h.shift(1), lo.shift(1)
    beta = (h_prev - l_prev) ** 2 + (h_t - l_t) ** 2
    gamma = (np.maximum(h_prev, h_t) - np.minimum(l_prev, l_t)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / _K - np.sqrt(gamma / _K)
    two_day = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    n_negative = int((two_day < 0).sum())
    two_day = two_day.clip(lower=0)
    pairs = max(window - 1, 1)  # `window` bars give window-1 two-day estimates
    return two_day.rolling(pairs, min_periods=pairs).mean(), n_negative


def vov_spread(ohlc: pd.DataFrame, window: int) -> pd.Series:
    """Volatility-over-volume full-spread estimate on day t from the ``window`` bars ending at t.

    Dollar volume is the split-adjusted close (``close / adj_factor`` when the price loader
    kept the factor) x split-adjusted volume, i.e. the dollar volume actually traded. Without
    ``adj_factor`` the dividend-adjusted close is used, which understates early-year dollar
    volume by the cumulative dividend factor (VoV ~10-15% high around 2006).
    """
    valid = (ohlc["volume"] > 0) & ohlc["close"].notna()
    close = ohlc["close"].where(valid)
    ret = close / close.shift(1) - 1  # NaN around invalid bars: skipped, not filled
    traded_close = close / ohlc["adj_factor"] if "adj_factor" in ohlc else close
    dollar_volume = traded_close * ohlc["volume"].where(valid)
    min_obs = int(np.ceil(VOV_MIN_FRACTION * window))
    sd = ret.rolling(window, min_periods=min_obs).std()
    dv = dollar_volume.rolling(window, min_periods=min_obs).mean()
    return VOV_CONSTANT * sd ** (2 / 3) / dv ** (1 / 3)


def edge_1m_spread(
    ticker: str, dates: pd.DatetimeIndex, window: int, cache_dir: Path | None = None
) -> pd.Series | None:
    """Trailing median (over ``window`` trading days ending at t) of daily 1-minute-bar EDGE
    estimates, on the price calendar ``dates``; None if no intraday file exists."""
    path = Path(cache_dir if cache_dir is not None else EDGE_1M_DIR) / f"{ticker}.parquet"
    if not path.exists():
        return None
    from auditor.costs.intraday import early_close_dates

    daily = pd.read_parquet(path)["edge_1m"]
    daily = daily[~daily.index.duplicated(keep="last")]
    # half-days: files made before 2026-10-07 used a 16:00 close on them; ignore those days
    daily = daily.drop(daily.index.intersection(early_close_dates()), errors="ignore")
    daily = daily.reindex(dates)
    return daily.rolling(window, min_periods=max(window // 2, 3)).median()


def half_spread(
    prices: pd.DataFrame, estimator: Estimator = "edge", window: int = 21
) -> pd.DataFrame:
    """Per-side cost as a fraction (half the estimated spread), date x ticker, lagged one bar.

    NaN where no estimate exists yet (warm-up, too few valid bars); the engine refuses to
    trade at a NaN cost rather than guessing one.
    """
    validate_prices(prices)
    if estimator not in ESTIMATORS:
        raise ValueError(f"estimator must be one of {ESTIMATORS}")
    if window < 3:
        raise ValueError("window must be at least 3 bars")
    cols: dict[str, pd.Series] = {}
    floored: dict[str, int] = {}
    zero_volume: dict[str, int] = {}
    missing_intraday: list[str] = []
    for ticker, g in prices.groupby(level="ticker", sort=True):
        fields = ["open", "high", "low", "close", "volume"] + (
            ["adj_factor"] if "adj_factor" in g.columns else []
        )
        ohlc = g.droplevel("ticker")[fields].astype(float)
        dead = ohlc["volume"] <= 0
        if dead.any():
            zero_volume[ticker] = int(dead.sum())
            ohlc.loc[dead, ["open", "high", "low", "close"]] = np.nan
        if estimator == "corwin_schultz":
            spread, n_neg = corwin_schultz_spread(ohlc, window)
        else:
            if estimator == "edge":
                spread = edge_spread(ohlc, window)
            elif estimator == "vov":
                spread = vov_spread(ohlc, window)
            else:
                spread = edge_1m_spread(ticker, ohlc.index, window)
                if spread is None:
                    missing_intraday.append(ticker)
                    spread = pd.Series(np.nan, index=ohlc.index)
            n_neg = int((spread < 0).sum())
            spread = spread.clip(lower=0)
        if n_neg:
            floored[ticker] = n_neg
        cols[ticker] = (spread / 2.0).shift(1)  # point-in-time: day t uses data up to t-1
    out = pd.DataFrame(cols).sort_index()
    out.index.name = "date"
    if floored:
        log.info("%s: floored %d negative estimates at zero", estimator, sum(floored.values()))
    if zero_volume:
        log.warning("%s: excluded %d zero-volume bars", estimator, sum(zero_volume.values()))
    out.attrs = {
        "estimator": estimator,
        "window": window,
        "lag": 1,
        "floored_negative": floored,
        "zero_volume_bars": zero_volume,
        "missing_intraday": missing_intraday,
    }
    return out
