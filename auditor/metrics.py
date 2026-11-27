"""Shared metric definitions (the design notes section 6.1).

Exact conventions, so tests and code agree:

* ``total_return = prod(1 + r) - 1``.
* ``sharpe = sqrt(252) * mean(r) / std(r)`` with sample std (``ddof=1``) and zero risk-free
  rate; NaN if fewer than 2 returns or all returns are equal (zero std: an exact check would
  divide by floating-point noise of about 1e-19 and give a Sharpe of about 1e16).
* Daily turnover on day t is ``sum(|traded_value| on t) / equity[t-1]``, where ``equity[t-1]``
  is the previous end-of-day net equity (``initial_capital`` on the first day): the capital
  in place when the trades happen. Days without trades count as 0.
  ``annual_turnover = 252 * mean(daily turnover)``.
* ``break_even_bps = 1e4 * (252 * mean(gross_returns)) / annual_turnover``. With the turnover
  definition above, charging ``c`` per side on every trade gives
  ``net_t = gross_t - c * turnover_t`` within a run, so mean net return is close to zero at
  ``c = break_even`` (to a small relative error: costs paid from cash shift gross returns
  slightly, see :mod:`auditor.engine`). Negative if the strategy loses money before costs;
  NaN if it never trades.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from auditor.types import TRADING_DAYS, BacktestResult


def _as_returns(r: pd.Series) -> np.ndarray:
    a = np.asarray(r, dtype=float)
    if a.size == 0:
        raise ValueError("empty return series")
    if not np.isfinite(a).all():
        raise ValueError("returns contain NaN or inf; never drop them silently")
    return a


def total_return(r: pd.Series) -> float:
    return float(np.prod(1.0 + _as_returns(r)) - 1.0)


def sharpe(r: pd.Series) -> float:
    a = _as_returns(r)
    if a.size < 2:
        return float("nan")
    sd = a.std(ddof=1)
    if np.ptp(a) == 0 or sd == 0 or not np.isfinite(sd):
        return float("nan")
    return float(np.sqrt(TRADING_DAYS) * a.mean() / sd)


def daily_turnover(result: BacktestResult) -> pd.Series:
    idx = result.gross_returns.index
    prev_equity = result.equity.shift(1).fillna(result.initial_capital)
    if (prev_equity <= 0).any():
        raise ValueError("equity hit zero or below; turnover is undefined")
    if len(result.trades):
        traded = (
            result.trades.assign(abs_value=result.trades["traded_value"].abs())
            .groupby(pd.DatetimeIndex(result.trades["date"]))["abs_value"]
            .sum()
            .reindex(idx, fill_value=0.0)
        )
    else:
        traded = pd.Series(0.0, index=idx)
    return traded / prev_equity


def annual_turnover(result: BacktestResult) -> float:
    return float(TRADING_DAYS * daily_turnover(result).mean())


def break_even_bps(result: BacktestResult) -> float:
    turnover = annual_turnover(result)
    if turnover == 0:
        return float("nan")
    return float(1e4 * TRADING_DAYS * _as_returns(result.gross_returns).mean() / turnover)


METRICS = {"total_return": total_return, "sharpe": sharpe}


def compute_metric(name: str, r: pd.Series) -> float:
    try:
        return METRICS[name](r)
    except KeyError:
        raise ValueError(f"unknown metric {name!r}; known: {sorted(METRICS)}") from None
