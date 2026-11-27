"""Out-of-sample and walk-forward statistics (the design notes section 6.4).

* :func:`yearly_stats`: return and Sharpe per calendar year, the share of positive years,
  the worst year and the maximum drawdown. A strategy whose Sharpe comes from one or two
  years is fragile even if its full-period Sharpe looks good.
* :func:`in_out_sample`: the Sharpe before and after a split date (in-sample vs
  out-of-sample) with Lo's (2002) two-sample z (conservative: the periods are treated as
  independent). Not run for ML templates: they hold no positions before the split (their
  training period has no track record to compare).
* :func:`walk_forward`: for templates that choose parameters by a grid search, re-run the
  search every year on the data before that year only (anchored walk-forward, the
  ``oos_start`` knob) and chain the next year's returns. Every reported day is then out of
  sample for the parameters used on it. Approximation: each year is taken from a separate
  run whose positions on 1 January already follow that year's parameters, so the trades
  that switch parameters at the year boundary are not charged (at most one rebalance a
  year).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from auditor.inject import effects as fx
from auditor.types import TRADING_DAYS, Strategy
from auditor.validator.sharpe import probabilistic_sharpe_ratio

MIN_DAYS_PER_YEAR = 21  # a partial year shorter than a month is not reported on its own


def _sharpe(r: pd.Series) -> float:
    a = r.to_numpy(dtype=float)
    if a.size < 2:
        return math.nan
    sd = a.std(ddof=1)
    return math.sqrt(TRADING_DAYS) * a.mean() / sd if sd > 0 else math.nan


def max_drawdown(returns: pd.Series) -> float:
    """Largest peak-to-trough fall of the compounded equity curve (a negative fraction; 0 if
    it never falls). The curve starts at 1 before the first return."""
    eq = np.concatenate([[1.0], np.cumprod(1.0 + returns.to_numpy(dtype=float))])
    peak = np.maximum.accumulate(eq)
    return float((eq / peak - 1.0).min())


def yearly_stats(returns: pd.Series) -> dict[str, Any]:
    if not isinstance(returns.index, pd.DatetimeIndex) or returns.empty:
        raise ValueError("returns need a non-empty DatetimeIndex")
    years = []
    for year, r in returns.groupby(returns.index.year):
        years.append({
            "year": int(year),
            "n_days": int(len(r)),
            "return": float(np.prod(1.0 + r.to_numpy(dtype=float)) - 1.0),
            "sharpe": _sharpe(r),
        })  # fmt: skip
    full = [y for y in years if y["n_days"] >= MIN_DAYS_PER_YEAR]
    return {
        "years": years,
        "n_years": len(full),
        "share_positive_years": (
            sum(y["return"] > 0 for y in full) / len(full) if full else math.nan
        ),
        "worst_year": min(full, key=lambda y: y["return"])["year"] if full else None,
        "worst_year_return": min(y["return"] for y in full) if full else math.nan,
        "max_drawdown": max_drawdown(returns),
    }


def in_out_sample(returns: pd.Series, split: str | pd.Timestamp) -> dict[str, Any]:
    """Sharpe before ``split`` (in sample) vs from ``split`` on (out of sample)."""
    split = pd.Timestamp(split)
    ins, oos = returns[returns.index < split], returns[returns.index >= split]
    test = fx.unpaired_sharpe_test(ins, oos)
    return {
        "split": str(split.date()),
        "sharpe_in_sample": test["flawed"],
        "sharpe_out_of_sample": test["fixed"],
        "delta": test["delta"],
        "z": test["z"],
        "n_days_in_sample": test["n_days"],
        "n_days_out_of_sample": test["n_days_fixed"],
        "test": test["test"],
    }


def _chosen(ns: dict[str, Any]) -> list:
    scores = ns["scores"]
    best = max(ns["GRID"], key=lambda p: np.nan_to_num(scores[p], nan=-np.inf))
    return list(best) if isinstance(best, tuple) else [best]


def walk_forward(
    strategy: Strategy, prices: pd.DataFrame, first_year: int | None = None
) -> dict[str, Any]:
    """Anchored walk-forward re-optimisation (see module docstring). ``first_year`` defaults
    to the year of the strategy's own search split. Returns the chained out-of-sample
    returns (``"returns"``, a Series) and per-year parameters and Sharpe ratios."""
    from auditor.diagnostics import _run, _signal_ns

    if "oos_start" not in strategy.default_knobs or not strategy.params.get("OPTIMIZE"):
        raise TypeError(f"walk_forward needs a strategy with a parameter search; {strategy.name}")
    start, end = pd.Timestamp(strategy.params["START"]), pd.Timestamp(strategy.params["END"])
    if first_year is None:
        first_year = pd.Timestamp(strategy.params["SPLIT_DATE"]).year
    if pd.Timestamp(f"{first_year}-01-01") <= start:
        raise ValueError("first_year must leave some data to search before it")
    pieces, years = [], []
    for year in range(first_year, end.year + 1):
        split = f"{year}-01-01"
        result = _run(strategy, prices, oos_start=split)
        r = result.net_returns
        r = r[(r.index >= pd.Timestamp(split)) & (r.index < pd.Timestamp(f"{year + 1}-01-01"))]
        if r.empty:
            continue
        pieces.append(r)
        ns = _signal_ns(strategy, prices, oos_start=split)
        n_scored = int(np.isfinite(np.asarray(list(ns["scores"].values()), dtype=float)).sum())
        years.append({
            "year": year,
            "params": _chosen(ns),
            "n_grid_points_scored": n_scored,  # 0: nothing traded before this year
            "n_days": int(len(r)),
            "sharpe": _sharpe(r),
        })  # fmt: skip
    if not pieces:
        raise ValueError("no out-of-sample days")
    chained = pd.concat(pieces)
    changes = sum(a["params"] != b["params"] for a, b in zip(years, years[1:], strict=False))
    as_written = fx.reported_returns(_run(strategy, prices))
    return {
        "returns": chained,
        "first_year": first_year,
        "years": years,
        "n_parameter_changes": int(changes),
        "sharpe_walk_forward": _sharpe(chained),
        "psr_walk_forward": probabilistic_sharpe_ratio(chained) if chained.std() > 0 else math.nan,
        "sharpe_as_reported": _sharpe(as_written),
        "report_start_as_reported": str(fx.report_start(_run(strategy, prices)).date()),
    }
