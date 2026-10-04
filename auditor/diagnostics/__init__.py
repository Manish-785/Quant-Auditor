"""Diagnostics (context.md section 6.1). Interface only; implementations land in week 1 step 6.

Each diagnostic re-runs a strategy with one methodology detail changed and returns a
:class:`~auditor.types.DiagnosticResult`. ``before`` is the strategy as written (its
``default_knobs``); ``after`` is the changed run. Diagnostics never decide the verdict.
"""

from __future__ import annotations

from collections.abc import Sequence

import pandas as pd

from auditor.types import DiagnosticResult, Strategy

__all__ = [
    "shift_test",
    "fill_lag_test",
    "cost_test",
    "purge_test",
    "time_split_test",
    "expanding_refit_test",
    "universe_test",
    "oos_test",
]

_TODO = "week 1 step 6: diagnostics"


def shift_test(
    strategy: Strategy, prices: pd.DataFrame, shift: int = 1, metric: str = "sharpe"
) -> DiagnosticResult:
    """LOOKAHEAD_SHIFT: re-run with ``signal_lag`` increased by ``shift``."""
    raise NotImplementedError(_TODO)


def fill_lag_test(
    strategy: Strategy, prices: pd.DataFrame, lag: int = 1, metric: str = "total_return"
) -> DiagnosticResult:
    """SAME_BAR_FILL: re-run with fills delayed by ``lag`` bars."""
    raise NotImplementedError(_TODO)


def cost_test(
    strategy: Strategy, prices: pd.DataFrame, sweep_bps: Sequence[float] = (0, 2, 5, 10, 20, 50)
) -> DiagnosticResult:
    """COSTS_MISSING: ``details`` holds break_even_bps, cost_range_bps, annual_turnover, sweep."""
    raise NotImplementedError(_TODO)


def purge_test(strategy: Strategy, prices: pd.DataFrame, embargo_days: int) -> DiagnosticResult:
    """FWD_LABEL_OVERLAP: purge/embargo the train/test boundary."""
    raise NotImplementedError(_TODO)


def time_split_test(strategy: Strategy, prices: pd.DataFrame) -> DiagnosticResult:
    """SHUFFLED_CV: replace a shuffled split with a time-ordered one."""
    raise NotImplementedError(_TODO)


def expanding_refit_test(strategy: Strategy, prices: pd.DataFrame) -> DiagnosticResult:
    """FULL_SAMPLE_FIT: refit parameters on an expanding window only."""
    raise NotImplementedError(_TODO)


def universe_test(
    strategy: Strategy, prices: pd.DataFrame, universe: Sequence[str]
) -> DiagnosticResult:
    """HINDSIGHT_UNIVERSE: re-run on a broader / point-in-time universe."""
    raise NotImplementedError(_TODO)


def oos_test(
    strategy: Strategy, prices: pd.DataFrame, split_date: str | pd.Timestamp
) -> DiagnosticResult:
    """IN_SAMPLE_REPORT: choose parameters before ``split_date``, report after it only."""
    raise NotImplementedError(_TODO)
