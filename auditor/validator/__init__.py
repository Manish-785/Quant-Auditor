"""Statistical validator (the design notes section 6.4): deterministic numbers about a backtest's
reported returns that the auditor may cite. No LLM produces any of them.

* :func:`validate` for a template instance: Sharpe and its probabilistic Sharpe ratio, the
  deflated Sharpe ratio when the strategy searched parameters, yearly stability,
  in-sample vs out-of-sample Sharpe, walk-forward re-optimisation (searching templates),
  Fama-French factor regression (when the factor file is present) and the capacity statement
  (cost model Layer 4, on the realistic-cost run).
* :func:`validate_returns` for a bare return series (e.g. from a real notebook run in the
  sandbox): the same numbers that need only returns (and optionally weights).

Everything is computed on the **reported period** of the strategy as written (its own
costs), except the capacity statement, which starts from the realistic-cost run (spread
model v1 + dated fees). Output is JSON-safe (non-finite numbers become ``None``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from auditor.costs.impact import CAPACITY_SIZES, capacity
from auditor.inject import effects as fx
from auditor.types import Strategy
from auditor.validator import factors as ff
from auditor.validator.periods import in_out_sample, walk_forward, yearly_stats
from auditor.validator.sharpe import (
    annualise,
    deflated_sharpe_ratio,
    min_track_record_length,
    moments,
    probabilistic_sharpe_ratio,
    trials_from_sharpes,
)

__all__ = ["validate", "validate_returns", "VALIDATOR_VERSION"]

# 2: exposure uses the previous day's positions; warm-up days excluded from track-record stats
VALIDATOR_VERSION = "2"


def _guard(fn, *args, **kwargs) -> dict[str, Any]:
    """Run one block; a block that cannot be computed reports why instead of failing the
    whole validation."""
    try:
        return fn(*args, **kwargs)
    except (ValueError, TypeError, FileNotFoundError, KeyError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


def sharpe_block(returns: pd.Series) -> dict[str, Any]:
    m = moments(returns)
    trl = min_track_record_length(m["sharpe"], m["skew"], m["kurtosis"])
    return {
        "sharpe_annual": annualise(m["sharpe"]),
        "psr_vs_zero": probabilistic_sharpe_ratio(returns),
        "skew": m["skew"],
        "kurtosis": m["kurtosis"],
        "n_days": m["n"],
        "min_track_record_days_95": trl,
        "min_track_record_years_95": trl / 252 if math.isfinite(trl) else trl,
    }


def dsr_block(
    returns: pd.Series, trial_sharpes: Sequence[float], annualised: bool = True
) -> dict[str, Any]:
    n, v = trials_from_sharpes(trial_sharpes, annualised=annualised)
    out = deflated_sharpe_ratio(returns, n, v)
    return {
        "dsr": out["dsr"],
        "sr0_annual": annualise(out["sr0"]),
        "n_trials": n,
        "trial_sharpe_sd_annual": annualise(math.sqrt(v)),
    }


def _factor_block(returns, weights, factors) -> dict[str, Any]:
    if factors is False:
        return {"skipped": "factor regression switched off"}
    try:
        f = ff.load_factors() if factors is None else factors
    except FileNotFoundError:
        return {"skipped": "no factor file; run scripts/download_ff_factors.py"}
    except (ValueError, KeyError, OSError) as e:  # a broken factor file
        return {"error": f"{type(e).__name__}: {e}"}
    return _guard(ff.factor_regression, returns, f, weights)


def _clean_returns(returns: pd.Series) -> pd.Series:
    """Daily returns on a sorted DatetimeIndex; leading non-finite values (NaN from
    ``pct_change``, or inf) are dropped, NaN or inf anywhere else is an error (never silently
    dropped)."""
    if not isinstance(returns, pd.Series) or not isinstance(returns.index, pd.DatetimeIndex):
        raise ValueError("returns must be a pd.Series with a DatetimeIndex")
    if not returns.index.is_monotonic_increasing or returns.index.has_duplicates:
        raise ValueError("returns index must be sorted and unique")
    r = returns.astype(float)
    finite = np.isfinite(r.to_numpy())
    if not finite.any():
        raise ValueError("returns contain no finite values")
    r = r.iloc[int(np.argmax(finite)) :]
    if not np.isfinite(r.to_numpy()).all():
        raise ValueError("returns contain NaN or inf after the first valid value")
    return r


def validate_returns(
    returns: pd.Series,
    weights: pd.DataFrame | None = None,
    trial_sharpes: Sequence[float] | None = None,
    trial_sharpes_annualised: bool = True,
    split: str | pd.Timestamp | None = None,
    factors: pd.DataFrame | bool | None = None,
) -> dict[str, Any]:
    """Validate a daily return series (all of it is treated as reported). ``split``: the
    first out-of-sample date, if the source has one; ``trial_sharpes``: Sharpe ratios of every
    variant tried, if known (enables the deflated Sharpe ratio)."""
    from auditor.diagnostics import _safe

    returns = _clean_returns(returns)
    out: dict[str, Any] = {
        "validator_version": VALIDATOR_VERSION,
        "start": str(returns.index[0].date()),
        "end": str(returns.index[-1].date()),
        "sharpe": _guard(sharpe_block, returns),
        "yearly": _guard(yearly_stats, returns),
        "factors": _factor_block(returns, weights, factors),
    }
    if trial_sharpes is not None:
        out["deflated_sharpe"] = _guard(dsr_block, returns, trial_sharpes, trial_sharpes_annualised)
    if split is not None:
        out["in_out_sample"] = _guard(in_out_sample, returns, split)
    return _safe(out)


def validate(
    strategy: Strategy,
    prices: pd.DataFrame,
    factors: pd.DataFrame | bool | None = None,
    sizes: Sequence[float] = CAPACITY_SIZES,
    walk_forward_years: bool = True,
) -> dict[str, Any]:
    """All validator numbers for a template instance (see the module docstring)."""
    from auditor.diagnostics import REALISTIC_COST_MODEL, _run, _safe, _signal_ns

    run = _run(strategy, prices)
    start = fx.report_start(run)
    r = run.net_returns.loc[start:]
    # the first day a position is held (weights are end-of-day positions, so the first
    # return earned with a position is the day after the first non-zero row)
    active = (run.weights.abs().sum(axis=1) > 0).shift(1, fill_value=False)
    first_active = active.idxmax() if active.any() else run.net_returns.index[0]
    # track-record statistics (PSR, minimum track record, DSR) count only days with a
    # position: warm-up days of zero return would overstate the record's length
    held = r.loc[first_active:] if first_active > start else r
    searched = bool(strategy.params.get("OPTIMIZE"))
    out: dict[str, Any] = {
        "validator_version": VALIDATOR_VERSION,
        "report_start": str(start.date()),
        "end": str(r.index[-1].date()),
        "sharpe": {**_guard(sharpe_block, held), "warmup_days_excluded": len(r) - len(held)},
        "yearly": _guard(yearly_stats, r),
    }
    if searched:
        scores = list(_signal_ns(strategy, prices)["scores"].values())
        block = _guard(dsr_block, held, scores)
        in_sample_report = strategy.default_knobs.get("oos_start") is None
        if not in_sample_report and "dsr" in block:
            # the reported days were not searched: the paper's DSR does not apply; deflating
            # an honest out-of-sample record by the grid's SR0 is a conservative bound only
            block["dsr_conservative"] = block.pop("dsr")
        out["deflated_sharpe"] = {**block, "reported_period_searched": in_sample_report}
    if start > first_active:  # in sample = from the first day a position is held
        out["in_out_sample"] = _guard(in_out_sample, run.net_returns.loc[first_active:], start)
    if searched and walk_forward_years:
        wf = _guard(walk_forward, strategy, prices)
        wf.pop("returns", None)
        out["walk_forward"] = wf
    out["factors"] = _factor_block(r, run.weights, factors)

    def _capacity() -> dict[str, Any]:
        real = _run(strategy, prices, cost_model=REALISTIC_COST_MODEL)
        return {"cost_model": REALISTIC_COST_MODEL, **capacity(real, prices, sizes, start)}

    out["capacity"] = _guard(_capacity)
    return _safe(out)
