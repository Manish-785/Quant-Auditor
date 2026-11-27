"""Cost model Layer 4: market impact, reported only as a capacity statement (the design notes 5.2).

Square-root law: trading ``Q`` dollars of an asset in a day costs about
``Y * sigma * sqrt(Q / ADV)`` per dollar traded, with ``sigma`` the asset's daily volatility
and ``ADV`` its average daily dollar volume (Almgren et al. 2005; Toth et al. 2011; Frazzini,
Israel & Moskowitz 2018). ``Y`` is "of order unity" across markets and periods (Bucci et al.
2019, "Co-impact"; Bouchaud et al. 2018, *Trades, Quotes and Prices*); we use ``Y = 1`` and
report the capacity for ``Y = 0.5`` and ``Y = 2`` as a band, since no estimate for our assets
and years is available to us. The law is measured for participation ``Q / ADV`` between about
0.1% and 10%; trades above 10% are counted and flagged (outside the tested range; real
impact there is uncertain).

How it is applied to a backtest run at capital ``C0`` (normally the realistic-cost run at
$100,000):

* Each day's trade in each asset is one order executed within the day. At account size
  ``A`` every order scales by ``A / C0``.
* ``sigma`` = standard deviation of the asset's daily close-to-close returns and ``ADV`` = mean
  daily dollar volume (traded price x volume, as the VoV spread estimator), both over the
  previous ``window`` days **ending the day before the trade** (point in time).
* Impact drag on day ``t`` at size ``A`` = sum of impact dollars / equity before the day =
  ``k_t * sqrt(A / C0)`` with ``k_t`` the drag at ``C0``: the drag grows with the square root
  of the account size, so the size at which the mean net return reaches zero (the
  **break-even size**) is ``C0 * (mean(r) / mean(k))^2``; 0 if ``mean(r) <= 0`` (it does not
  work at any size); null (JSON) with ``break_even_note`` if it never trades.
* Spread and fees are held at the base run's level (fees in bps fall at larger sizes as the
  $1 minimum stops binding, so this is slightly conservative). Compounding of the drag is
  ignored (it is small next to the effect being measured).
* The whole day's volume is assumed available to each order. Our fills are at the open or
  the close, where auction volume is a fraction of the day's, so this flatters capacity
  (the statement is an upper bound in that respect).
* Zero-volume bars (and the returns into and out of them) are left out of ``sigma`` and
  ``ADV``, as in the VoV spread estimator; a window needs 80% valid observations.
* Trades whose asset has no volume history yet (``ADV`` missing or zero) cannot be assessed:
  they are counted and left out.
* Short positions need borrowing; we flag them and do not invent a borrow rate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from auditor.types import TRADING_DAYS, BacktestResult

IMPACT_Y = 1.0
IMPACT_Y_BAND = (0.5, 2.0)
CAPACITY_SIZES = (100_000.0, 1_000_000.0, 10_000_000.0)
IMPACT_WINDOW = 20
MAX_TESTED_PARTICIPATION = 0.10
MIN_VALID_SHARE = 0.8  # as the spread estimators: one zero-volume day must not blank a month


def volatility_and_adv(prices: pd.DataFrame, window: int = IMPACT_WINDOW) -> pd.DataFrame:
    """Per (date, ticker): ``sigma`` and ``adv`` from the ``window`` days before each date
    (shifted one bar: nothing from the trade date itself)."""
    min_obs = math.ceil(MIN_VALID_SHARE * window)
    out = []
    for ticker, g in prices.groupby(level="ticker", sort=False):
        g = g.droplevel("ticker")
        valid = g["volume"] > 0
        close = g["close"].where(valid)
        traded_close = close / g["adj_factor"] if "adj_factor" in g else close
        ret = close / close.shift(1) - 1  # NaN around zero-volume bars: skipped, not filled
        sigma = ret.rolling(window, min_periods=min_obs).std().shift(1)
        dollar_volume = traded_close * g["volume"].where(valid)
        adv = dollar_volume.rolling(window, min_periods=min_obs).mean().shift(1)
        frame = pd.DataFrame({"sigma": sigma, "adv": adv})
        frame["ticker"] = ticker
        out.append(frame.set_index("ticker", append=True))
    return pd.concat(out).sort_index()


def impact_drag(
    result: BacktestResult, prices: pd.DataFrame, y: float = IMPACT_Y,
    window: int = IMPACT_WINDOW,
) -> tuple[pd.Series, pd.DataFrame]:  # fmt: skip
    """Daily impact drag ``k_t`` (fraction of equity) at the run's own capital, and the trade
    table with ``sigma``, ``adv``, ``participation`` and ``impact_frac`` per trade."""
    trades = result.trades.copy()
    idx = result.net_returns.index
    if trades.empty:
        return pd.Series(0.0, index=idx), trades.assign(
            sigma=[], adv=[], participation=[], impact_frac=[]
        )
    trades["date"] = pd.DatetimeIndex(trades["date"])
    traded = prices[prices.index.get_level_values("ticker").isin(trades["ticker"].unique())]
    va = volatility_and_adv(traded, window)
    key = pd.MultiIndex.from_arrays([trades["date"], trades["ticker"]], names=["date", "ticker"])
    va = va.reindex(key)
    trades["sigma"] = va["sigma"].to_numpy()
    trades["adv"] = va["adv"].to_numpy()
    q = trades["traded_value"].abs()
    ok = (trades["adv"] > 0) & trades["sigma"].notna()
    trades["participation"] = np.where(ok, q / trades["adv"].where(ok, 1.0), np.nan)
    trades["impact_frac"] = y * trades["sigma"] * np.sqrt(trades["participation"])
    dollars = (trades["impact_frac"] * q).where(ok, 0.0)
    prev_equity = result.equity.shift(1).fillna(result.initial_capital)
    per_day = dollars.groupby(trades["date"]).sum().reindex(idx, fill_value=0.0)
    return per_day / prev_equity, trades


def capacity(
    result: BacktestResult,
    prices: pd.DataFrame,
    sizes: Sequence[float] = CAPACITY_SIZES,
    start: str | pd.Timestamp | None = None,
    y: float = IMPACT_Y,
    y_band: tuple[float, float] = IMPACT_Y_BAND,
    window: int = IMPACT_WINDOW,
) -> dict[str, Any]:
    """Capacity statement for ``result`` (net returns already after spread and fees) from
    ``start`` (default: the reported period, ``meta["report_start"]``)."""
    c0 = result.initial_capital
    start = pd.Timestamp(result.meta.get("report_start", result.net_returns.index[0])
                         if start is None else start)  # fmt: skip
    k_all, trades = impact_drag(result, prices, 1.0, window)  # drag per unit of Y
    days = result.net_returns.index >= start
    r = result.net_returns[days].to_numpy(dtype=float)
    k = k_all[days].to_numpy(dtype=float)
    if r.size < 2:
        raise ValueError("need at least 2 days from start")
    t = trades[trades["date"] >= start] if len(trades) else trades
    assessed = t["participation"].notna() if len(t) else pd.Series(dtype=bool)
    rows = []
    for size in sizes:
        scale = math.sqrt(size / c0)
        net = r - y * k * scale
        sd = net.std(ddof=1)
        part = t.loc[assessed, "participation"] * size / c0 if len(t) else pd.Series(dtype=float)
        q = (t.loc[assessed, "traded_value"].abs() * size / c0) if len(t) else part
        frac = y * t.loc[assessed, "impact_frac"] * scale if len(t) else part
        rows.append({
            "size": float(size),
            "impact_bps_per_side": float(1e4 * (frac * q).sum() / q.sum()) if q.sum() > 0 else 0.0,
            "annual_drag": float(TRADING_DAYS * y * k.mean() * scale),
            "sharpe_after_impact": float(math.sqrt(TRADING_DAYS) * net.mean() / sd)
            if sd > 0 else math.nan,
            "mean_return_annual": float(TRADING_DAYS * net.mean()),
            "median_participation": float(part.median()) if len(part) else math.nan,
            "max_participation": float(part.max()) if len(part) else math.nan,
            "share_trades_above_tested_range": float((part > MAX_TESTED_PARTICIPATION).mean())
            if len(part) else 0.0,
        })  # fmt: skip

    def break_even(y_: float) -> float | None:
        if k.mean() <= 0:  # no assessed trades: impact never binds (JSON null, see the note)
            return None
        if r.mean() <= 0:
            return 0.0
        return float(c0 * (r.mean() / (y_ * k.mean())) ** 2)

    w = result.weights[result.weights.index >= start]
    gross = w.abs().sum(axis=1)
    short = w.clip(upper=0).abs().sum(axis=1)
    short_share = float((short / gross.where(gross > 0)).mean()) if (gross > 0).any() else 0.0
    sd0 = r.std(ddof=1)
    return {
        "model": f"square-root law, Y={y:g}, {window}-day sigma and ADV, lagged one bar",
        "base_capital": c0,
        "report_start": str(start.date()),
        "sharpe_before_impact": float(math.sqrt(TRADING_DAYS) * r.mean() / sd0)
        if sd0 > 0
        else math.nan,
        "sizes": rows,
        "break_even_size": break_even(y),
        "break_even_size_band": [break_even(y_band[1]), break_even(y_band[0])],
        "break_even_note": "no assessed trades: no impact" if k.mean() <= 0 else None,
        "n_trades": int(len(t)),
        "n_trades_unassessed": int((~assessed).sum()) if len(t) else 0,
        "needs_borrow": bool((w < 0).any().any()),
        "short_share_of_gross": short_share,
    }
