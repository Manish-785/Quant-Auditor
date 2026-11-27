"""The one backtest engine every template runs through (target weights -> BacktestResult).

Keeping fill timing, drift and cost accounting in one place means a fill-timing bug can only
exist where we inject it on purpose.

Timing model (daily bars; returns are close-to-close; the first day's return is 0):

* ``target_weights.loc[t]`` is the portfolio decided from information up to the **close of
  day t**. A row that is all NaN means "no rebalance on t, let positions drift"; a row that is
  partly NaN is an error (use 0 for "no position"). Tickers missing from the columns count as 0.
* ``signal_lag=k`` delays every decision by k extra trading days (0 = as written).
* ``fill`` decides when a decision from day t is executed:

  ============  ====================  ====================================================
  fill          executed at           notes
  ============  ====================  ====================================================
  same_close    close of day t        uses the price the signal was computed from (flaw)
  next_open     open of day t+1       overnight t -> t+1 is earned at the old weights
  next_close    close of day t+1
  ============  ====================  ====================================================

* Between rebalances, weights drift with prices (buy-and-hold); a rebalance trades from the
  drifted weights to the target, so traded value is exact. With ``drift_band=b``, a day
  without a new target still trades back to the last target if any weight has drifted more
  than ``b`` away from it (tolerance-band rebalancing; keeps e.g. a held short from growing
  without limit).
* Costs: ``cost_per_side`` (fraction of traded value; scalar or date x ticker) plus an
  optional dollar ``fee_fn(trades_of_the_day) -> fees``. Trades are sized on equity before
  the day's costs, and costs are paid from cash at the close of the trade date, as in a real
  account: positions keep their shares, so the ``trades`` ledger reconciles exactly with the
  positions held. Within each run ``net_t = gross_t - c * turnover_t`` holds exactly, with
  ``turnover_t`` = day t traded value / previous close's equity (the design notes section 6.1).
  Paying costs from cash raises exposure by about cost/equity, so gross returns shift slightly
  with costs (roughly the cost fraction times the day's return); break-even computed from a
  cost-free run is therefore accurate to a small relative error, not exact.
* Holding or trading an asset on a day it has no bar raises an error; nothing is filled in.
* Lags and ``next_*`` fills count bars on the union calendar of all tickers in ``prices``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd

from auditor.types import FILL_MODES, BacktestResult, validate_prices

ENGINE_VERSION = "1"
_TINY = 1e-12
TRADE_FRAME_COLUMNS = ["date", "ticker", "traded_value", "shares", "price", "fill"]

CostPerSide = float | pd.DataFrame | None
FeeFn = Callable[[pd.DataFrame], "pd.Series | np.ndarray"]


def _prepare_targets(
    target: pd.DataFrame, dates: pd.DatetimeIndex, tickers: pd.Index
) -> pd.DataFrame:
    if not isinstance(target.index, pd.DatetimeIndex):
        raise ValueError("target_weights must have a DatetimeIndex")
    if not target.index.is_monotonic_increasing or target.index.has_duplicates:
        raise ValueError("target_weights index must be sorted and unique")
    off_calendar = target.index.difference(dates)
    if len(off_calendar):
        raise ValueError(f"target date {off_calendar[0].date()} is not in the price calendar")
    unknown = target.columns.difference(tickers)
    if len(unknown):
        held = target[unknown].fillna(0.0).ne(0.0).any()
        if held.any():
            raise ValueError(f"target tickers without prices: {list(held[held].index)[:5]}")
        target = target.drop(columns=unknown)  # zero weight on an unpriced ticker is harmless
    vals = target.to_numpy(dtype=float)
    if np.isinf(vals).any():
        raise ValueError("target_weights contains inf")
    nan = np.isnan(vals)
    partial = nan.any(axis=1) & ~nan.all(axis=1)
    if partial.any():
        raise ValueError(
            f"target row {target.index[partial][0].date()} is partly NaN; use 0 for no "
            "position, or an all-NaN row for 'no rebalance'"
        )
    full = target.reindex(columns=tickers).astype(float)
    rebalance_rows = ~nan.all(axis=1)
    full.loc[rebalance_rows] = full.loc[rebalance_rows].fillna(0.0)
    return full.reindex(dates)  # dates without a row -> all NaN -> no rebalance


def _cost_matrix(cost_per_side: CostPerSide, dates, tickers) -> np.ndarray:
    if cost_per_side is None:
        return np.zeros((len(dates), len(tickers)))
    if isinstance(cost_per_side, pd.DataFrame):
        c = cost_per_side.reindex(index=dates, columns=tickers).to_numpy(dtype=float)
    else:
        c = np.full((len(dates), len(tickers)), float(cost_per_side))
    if (c[~np.isnan(c)] < 0).any() or np.isinf(c).any():
        raise ValueError("cost_per_side must be finite and >= 0")
    return c  # NaN is only an error where a trade happens (checked in the loop)


def backtest(
    target_weights: pd.DataFrame,
    prices: pd.DataFrame,
    *,
    fill: str = "next_open",
    signal_lag: int = 0,
    cost_per_side: CostPerSide = None,
    fee_fn: FeeFn | None = None,
    drift_band: float | None = None,
    cost_model: str = "none",
    initial_capital: float = 1_000_000.0,
    meta: Mapping[str, Any] | None = None,
) -> BacktestResult:
    """Simulate ``target_weights`` on ``prices``; see the module docstring for the timing model."""
    validate_prices(prices)
    if fill not in FILL_MODES:
        raise ValueError(f"fill must be one of {FILL_MODES}, got {fill!r}")
    if isinstance(signal_lag, bool) or not isinstance(signal_lag, int | np.integer):
        raise ValueError("signal_lag must be an integer")
    if signal_lag < 0:
        raise ValueError("signal_lag must be >= 0")
    if not initial_capital > 0:
        raise ValueError("initial_capital must be positive")
    if drift_band is not None and not drift_band > 0:
        raise ValueError("drift_band must be positive")

    close = prices["close"].unstack("ticker")
    dates, tickers = close.index, close.columns
    open_ = prices["open"].unstack("ticker").reindex(index=dates, columns=tickers)

    shift = int(signal_lag) + (0 if fill == "same_close" else 1)
    F = _prepare_targets(target_weights, dates, tickers).shift(shift).to_numpy(dtype=float)
    rebalance = ~np.isnan(F).all(axis=1)
    cost = _cost_matrix(cost_per_side, dates, tickers)

    C, Op = close.to_numpy(dtype=float), open_.to_numpy(dtype=float)
    prev_c = np.vstack([np.full((1, len(tickers)), np.nan), C[:-1]])
    with np.errstate(invalid="ignore"):
        r_cc, r_on, r_id = C / prev_c - 1.0, Op / prev_c - 1.0, C / Op - 1.0
    at_open = fill == "next_open"
    fill_px = Op if at_open else C

    n, m = C.shape
    gross, net, equity = np.zeros(n), np.zeros(n), np.zeros(n)
    W = np.zeros((n, m))
    t_idx: list[np.ndarray] = []  # per trade day: row index, ticker indices, values, prices
    t_k: list[np.ndarray] = []
    t_val: list[np.ndarray] = []
    t_px: list[np.ndarray] = []
    t_fee: list[np.ndarray] = []
    pos, E = np.zeros(m), float(initial_capital)
    last_target = np.zeros(m)
    n_band_rebalances = 0

    def hold(w: np.ndarray, r: np.ndarray, t: int, what: str) -> tuple[float, np.ndarray]:
        """Portfolio return of weights ``w`` over one period, and the drifted weights."""
        held = np.abs(w) > _TINY
        if not held.any():
            return 0.0, w.copy()
        bad = held & np.isnan(r)
        if bad.any():
            raise ValueError(
                f"position in {tickers[bad.argmax()]} has no {what} return on {dates[t].date()}"
            )
        r = np.where(held, r, 0.0)
        p = float(w @ r)
        if 1.0 + p <= 0:
            raise ValueError(f"portfolio wiped out on {dates[t].date()}")
        return p, w * (1.0 + r) / (1.0 + p)

    for t in range(n):
        E_prev = E
        p_a, drifted = hold(pos, r_on[t] if at_open else r_cc[t], t, "pre-fill")
        E_fill = E_prev * (1.0 + p_a)

        band_hit = (
            drift_band is not None
            and not rebalance[t]
            and float(np.max(np.abs(drifted - last_target))) > drift_band
        )
        if rebalance[t] or band_hit:
            if rebalance[t]:
                last_target = F[t].copy()
            else:
                n_band_rebalances += 1
            new = last_target.copy()
            delta = new - drifted
            delta[np.abs(delta) < _TINY] = 0.0
        else:
            new, delta = drifted, np.zeros(m)

        if at_open:
            p_b, end_pos = hold(new, r_id[t], t, "intraday")
            g = (1.0 + p_a) * (1.0 + p_b) - 1.0
        else:
            g, end_pos = p_a, new

        day_cost = 0.0
        k = np.flatnonzero(delta)
        if k.size:
            traded = delta[k] * E_fill
            px, c = fill_px[t, k], cost[t, k]
            if np.isnan(px).any():
                bad = tickers[k[np.isnan(px)][0]]
                raise ValueError(f"trade in {bad} on {dates[t].date()}, which has no bar")
            if np.isnan(c).any():
                bad = tickers[k[np.isnan(c)][0]]
                raise ValueError(f"no cost estimate for {bad} on {dates[t].date()}")
            day_cost = float(np.abs(traded) @ c)
            if fee_fn is not None:
                day = pd.DataFrame(
                    {
                        "date": dates[t],
                        "ticker": tickers[k],
                        "traded_value": traded,
                        "shares": traded / px,
                        "price": px,
                        "fill": "open" if at_open else "close",
                    }
                )
                f = np.asarray(fee_fn(day), dtype=float)
                if f.shape != (k.size,) or not np.isfinite(f).all() or (f < 0).any():
                    raise ValueError("fee_fn must return one finite, non-negative fee per trade")
                day_cost += float(f.sum())
                t_fee.append(f)
            t_idx.append(np.full(k.size, t))
            t_k.append(k)
            t_val.append(traded)
            t_px.append(px)

        E_pre = E_prev * (1.0 + g)
        E = E_pre - day_cost
        if E <= 0:
            raise ValueError(f"equity fell to {E:.2f} on {dates[t].date()}")
        # Costs are paid from cash: positions keep their shares, so their weight in the
        # (smaller) post-cost equity rises slightly.
        pos = end_pos * (E_pre / E)
        gross[t], net[t], equity[t], W[t] = g, E / E_prev - 1.0, E, pos

    if t_idx:
        rows, cols = np.concatenate(t_idx), np.concatenate(t_k)
        values, fill_prices = np.concatenate(t_val), np.concatenate(t_px)
        trades = pd.DataFrame(
            {
                "date": dates[rows],
                "ticker": tickers[cols],
                "traded_value": values,
                "shares": values / fill_prices,
                "price": fill_prices,
                "fill": "open" if at_open else "close",
            }
        )
        if fee_fn is not None:
            trades["fee"] = np.concatenate(t_fee)
    else:
        trades = pd.DataFrame({c: [] for c in TRADE_FRAME_COLUMNS})
    result_meta = {
        "initial_capital": float(initial_capital),
        "fill": fill,
        "signal_lag": int(signal_lag),
        "cost_model": cost_model,
        "engine_version": ENGINE_VERSION,
        "n_rebalances": int(rebalance.sum()),
        "n_band_rebalances": n_band_rebalances,
        "drift_band": drift_band,
        "n_trades": len(trades),
        "avg_gross_exposure": float(np.abs(W).sum(axis=1).mean()),
        **(dict(meta) if meta else {}),
    }
    return BacktestResult(
        gross_returns=pd.Series(gross, index=dates, name="gross"),
        net_returns=pd.Series(net, index=dates, name="net"),
        weights=pd.DataFrame(W, index=dates, columns=tickers),
        trades=trades,
        equity=pd.Series(equity, index=dates, name="equity"),
        meta=result_meta,
    )
