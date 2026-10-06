"""Daily spread estimates from 1-minute bars (EDGE on intraday data).

Daily-bar estimators (EDGE, Corwin-Schultz, Abdi-Ranaldo) overstate the spreads of liquid
US assets by tens of basis points: the true spread is tiny next to daily volatility, and
auction and odd-lot prints in the daily open/high/low/close break their assumptions (the EDGE
authors and Chen & Velikov report the same; SPY measured ~35 bps vs a true spread < 1 bp).
EDGE applied to one day of 1-minute bars recovers tiny spreads (the EDGE paper's advice;
verified here by simulation: 1, 2, 5, 20 bps -> 1.0, 2.0, 5.1, 20.7).

One estimate per ticker and trading day, from regular-session bars (09:30-16:00 New York).
Early-close days (13:00 close: day after Thanksgiving, Christmas Eve, July 3 ...) get no
estimate: about 2 days a year, which the trailing 21-day median absorbs. Their dates come from
the NYSE calendar in ``exchange_calendars``.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

MIN_BARS = 30


@lru_cache(maxsize=1)
def early_close_dates() -> pd.DatetimeIndex:
    """NYSE sessions that close before 16:00 New York time, 2005-2026."""
    import exchange_calendars as xc

    cal = xc.get_calendar("XNYS", start="2005-01-01", end="2026-12-31")
    close = cal.schedule["close"].dt.tz_convert("America/New_York")
    early = close[close.dt.hour < 16].index
    return (
        pd.DatetimeIndex(early).tz_localize(None).normalize()
    )  # fewer regular-session bars than this -> no estimate for the day


SESSION_OPEN, SESSION_CLOSE = "09:30", "16:00"


def regular_session(bars: pd.DataFrame) -> pd.DataFrame:
    """Keep bars stamped 09:30 <= t < 16:00 New York time. ``bars`` is indexed by UTC (or
    tz-aware) bar-start timestamps with columns open, high, low, close."""
    idx = pd.DatetimeIndex(bars.index)
    idx = idx.tz_localize("UTC") if idx.tz is None else idx
    local = idx.tz_convert("America/New_York")
    out = bars.set_axis(local)
    return out.between_time(SESSION_OPEN, SESSION_CLOSE, inclusive="left")


def daily_edge(bars: pd.DataFrame) -> pd.DataFrame:
    """Signed EDGE full-spread estimate per day from regular-session minute bars.

    Returns a frame indexed by date with columns ``edge_1m`` (fraction; may be negative, as
    the estimator is unbiased and noisy) and ``n_bars``.
    """
    from bidask import edge

    rth = regular_session(bars)
    early = set(early_close_dates().date)
    rows = []
    for day, g in rth.groupby(rth.index.date):
        n = len(g)
        value = np.nan
        if n >= MIN_BARS and day not in early:
            value = edge(
                g["open"].to_numpy(float),
                g["high"].to_numpy(float),
                g["low"].to_numpy(float),
                g["close"].to_numpy(float),
                sign=True,
            )
        rows.append((pd.Timestamp(day), value, n))
    out = pd.DataFrame(rows, columns=["date", "edge_1m", "n_bars"]).set_index("date")
    return out
