"""Core data types for strategies and diagnostics (the design notes section 6.1).

Conventions (precise, so A's code and B's known-answer tests agree):

* ``prices``: DataFrame with a (``date``, ``ticker``) MultiIndex, sorted, unique, columns
  ``open, high, low, close, volume``. A missing bar is a missing row; NaN is not allowed.
  One price-adjustment setting for all OHLC columns.
* Returns are simple daily returns on a DatetimeIndex (no NaN). ``gross_returns`` exclude all
  costs; ``net_returns`` include them; both share one index.
* ``equity`` is end-of-day **net** equity on the same index:
  ``equity[t] = meta["initial_capital"] * prod(1 + net_returns[:t])``.
* ``weights`` are the end-of-day positions after the day's trades (after fill timing), as a
  fraction of that day's closing equity, indexed like the returns: ``weights[t]`` is held
  over the return of day t + 1 (so exposure during day t is ``weights.shift(1)``).
* ``trades`` has columns ``date, ticker, traded_value`` (signed dollars; buys > 0, sells < 0).
  Every buy and every sell is a row. Trade dates must be on the returns index.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol, TypedDict, get_args, runtime_checkable

import numpy as np
import pandas as pd

TRADING_DAYS = 252
PRICE_COLUMNS = ("open", "high", "low", "close", "volume")
TRADE_COLUMNS = ("date", "ticker", "traded_value")

FillMode = Literal["same_close", "next_open", "next_close"]
FitWindow = Literal["full", "expanding"]
SplitMode = Literal["shuffled", "time"]
FILL_MODES: tuple[str, ...] = get_args(FillMode)
FIT_WINDOWS: tuple[str, ...] = get_args(FitWindow)
SPLIT_MODES: tuple[str, ...] = get_args(SplitMode)


class Knobs(TypedDict, total=False):
    """Methodology details a diagnostic may override when it re-runs a strategy.

    A template only accepts the knobs that make sense for its family (section 5.1) and raises
    ``TypeError`` on others. Its own defaults are in ``strategy.default_knobs``.
    """

    signal_lag: int  # extra bars of delay applied to the signal (0 = as written)
    fill: FillMode  # when an order generated from bar t's close is filled
    cost_model: str | None  # cost model name (see auditor.costs.cost_model_name); None = no costs
    fit_window: FitWindow  # data used to fit parameters / scalers / models
    split: SplitMode  # train/test split for ML templates
    embargo_days: int  # bars dropped between train and test (purge + embargo)
    universe: list[str] | None  # tickers to trade; None = template default
    lookahead: bool  # the signal reads data from after the decision (LOOKAHEAD_SHIFT)
    oos_start: str | None  # first reported date after a parameter search; None = report all


class DiagnosticResult(TypedDict):
    diagnostic: str  # one of auditor.contracts.DIAGNOSTICS
    metric: str  # e.g. "sharpe", "total_return"
    before: float | None  # metric as the strategy is written (None if not finite)
    after: float | None  # metric with the methodology fixed / perturbed (None if not finite)
    cost_model: str  # cost model behind before/after, or "none"
    details: dict[str, Any]


def validate_prices(prices: pd.DataFrame) -> None:
    """Raise ``ValueError`` if ``prices`` breaks the section 6.1 price contract."""
    if not isinstance(prices.index, pd.MultiIndex) or list(prices.index.names) != [
        "date",
        "ticker",
    ]:
        raise ValueError("prices must have a (date, ticker) MultiIndex")
    if not isinstance(prices.index.levels[0], pd.DatetimeIndex):
        raise ValueError("the date level must be datetime")
    missing = [c for c in PRICE_COLUMNS if c not in prices.columns]
    if missing:
        raise ValueError(f"prices is missing columns {missing}")
    if not prices.index.is_monotonic_increasing or prices.index.has_duplicates:
        raise ValueError("prices index must be sorted and unique")
    ohlcv = prices[list(PRICE_COLUMNS)]
    if ohlcv.isna().any().any():
        raise ValueError("prices contains NaN; drop missing bars as rows instead")
    if (ohlcv[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("prices must be positive")
    if (prices["high"] < prices["low"]).any():
        raise ValueError("high < low in some rows")
    if (prices["volume"] < 0).any():
        raise ValueError("volume must be non-negative")


def _check_series(name: str, s: Any) -> None:
    if not isinstance(s, pd.Series) or not isinstance(s.index, pd.DatetimeIndex):
        raise ValueError(f"{name} must be a pd.Series with a DatetimeIndex")
    if not s.index.is_monotonic_increasing or s.index.has_duplicates:
        raise ValueError(f"{name} index must be sorted and unique")
    if not np.isfinite(s.to_numpy(dtype=float)).all():
        raise ValueError(f"{name} contains NaN or inf")


@dataclass
class BacktestResult:
    gross_returns: pd.Series
    net_returns: pd.Series
    weights: pd.DataFrame
    trades: pd.DataFrame
    equity: pd.Series
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.validate()

    @property
    def initial_capital(self) -> float:
        return float(self.meta["initial_capital"])

    def validate(self) -> None:
        for name in ("gross_returns", "net_returns", "equity"):
            _check_series(name, getattr(self, name))
        idx = self.gross_returns.index
        if len(idx) == 0:
            raise ValueError("empty backtest")
        if not (self.net_returns.index.equals(idx) and self.equity.index.equals(idx)):
            raise ValueError("gross_returns, net_returns and equity must share one index")
        if not self.weights.index.equals(idx):
            raise ValueError("weights must be indexed like the returns")
        if float(self.meta.get("initial_capital", 0)) <= 0:
            raise ValueError("meta['initial_capital'] must be a positive number")
        expected = self.initial_capital * (1.0 + self.net_returns).cumprod()
        if not np.allclose(self.equity.to_numpy(), expected.to_numpy(), rtol=1e-6, atol=1e-9):
            raise ValueError("equity must equal initial_capital * cumprod(1 + net_returns)")
        if tuple(self.trades.columns[:3]) != TRADE_COLUMNS:
            raise ValueError(f"trades must start with columns {TRADE_COLUMNS}")
        if len(self.trades):
            if not pd.DatetimeIndex(self.trades["date"]).isin(idx).all():
                raise ValueError("every trade date must be on the returns index")
            if not np.isfinite(self.trades["traded_value"].to_numpy(dtype=float)).all():
                raise ValueError("traded_value contains NaN or inf")


@runtime_checkable
class Strategy(Protocol):
    """A strategy template instance (a rendered flawed or clean variant)."""

    name: str
    default_knobs: Mapping[str, Any]

    def run(self, prices: pd.DataFrame, **knobs: Any) -> BacktestResult: ...
