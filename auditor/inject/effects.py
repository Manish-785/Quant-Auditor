"""How much an injected flaw changes the result, and the severity label that follows from it
(the design notes section 5.3, decided 2026-10-07).

Every comparison uses the **reported period** only (``meta["report_start"]``: the test period
for ML templates, the out-of-sample period for strategies with a parameter search, else the
whole backtest), and net returns, i.e. after the costs the strategy charges.

* Sharpe flaws (all but the two below): ``delta`` = annualised Sharpe of the flawed run minus
  the run with the flaw fixed, on the same days, tested with the Jobson-Korkie test as
  corrected by Memmel (2003). Severity (one-sided, see below): **low** if z < 2 or
  delta < 0.1, **high** if delta >= 0.5, else **medium**. HINDSIGHT_UNIVERSE's fixed run is
  the clean control: a same-size sample of stocks that were large in 2005 (still a survivor
  list, so the effect is understated).
* IN_SAMPLE_REPORT (decided 2026-10-07, option B): the gap between the reported and the
  honest out-of-sample Sharpe mixes the flaw with luck (with 2-4 out-of-sample years it is
  never significant on one backtest), so severity uses the **expected selection inflation**
  instead: how far the best of the N grid points is expected to sit above the others by
  chance alone, the expected maximum Sharpe of the deflated Sharpe ratio (Bailey & Lopez de
  Prado 2014) computed from the dispersion of the grid's own Sharpe ratios. It is an
  expectation, not a noisy measurement, so there is no z gate: low if < 0.1, high if >= 0.5,
  else medium; low if the reported Sharpe is <= 0 (nobody trusts a losing strategy). The
  reported-vs-honest gap and its z are recorded too.
* SHUFFLED_CV: the flaw inflates the reported accuracy (its test days are scattered over the
  whole sample, so its Sharpe is not comparable). The effect is the accuracy difference
  (percentage points) between the shuffled-split model and the time-split model **on the
  same test days** (the shuffled test days after the split date), with a Newey-West
  standard error (lag = label horizon: neighbouring labels overlap). Comparing the two
  reported accuracies instead (different days) is recorded too but is too noisy to decide
  anything on one backtest. Severity (one-sided): low if z < 2 or delta < 2 pp, high if
  delta >= 5 pp.
* COSTS_MISSING: section 5.2's rule on the flawed (cost-free) run: break-even cost against
  the spread model's range plus fees. A strategy that loses money before costs (break-even
  <= 0) gets **low**: adding costs cannot change the conclusion that it does not work.

Severity measures how much the flaw **overstates** the result: an effect in the other
direction (the flawed backtest looks worse than the fixed one) is still a flaw, but it does
not make anyone trust a strategy they should not, so it is "low". The test is therefore
one-sided (z >= 2: a 2.3% false-positive rate per pair; a placebo of 220 pairs with no flaw
gave the expected rate). Flaws with no real effect still get a few "medium"/"high" labels
by chance at that rate; the raw effect and z are stored with every finding, so labels can
be re-derived with another rule without regenerating the data.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from auditor.costs.fees import DEFAULT_FEE_TABLE, fee_bps
from auditor.costs.model import cached_spread_model, cost_severity
from auditor.metrics import annual_turnover, break_even_bps
from auditor.types import TRADING_DAYS, BacktestResult

SHARPE_LOW, SHARPE_HIGH = 0.1, 0.5  # annualised Sharpe difference
ACCURACY_LOW, ACCURACY_HIGH = 0.02, 0.05  # accuracy difference (fraction)
Z_SIGNIFICANT = 2.0


# ------------------------------------------------------------------ reported period


def report_start(result: BacktestResult) -> pd.Timestamp:
    return pd.Timestamp(result.meta.get("report_start", result.net_returns.index[0]))


def restrict(result: BacktestResult, start: pd.Timestamp | str | None = None) -> BacktestResult:
    """``result`` cut to the days from ``start`` (default: its reported period), with equity
    rebased so the restricted result is a valid :class:`BacktestResult` on its own."""
    start = report_start(result) if start is None else pd.Timestamp(start)
    idx = result.net_returns.index
    keep = idx >= start
    if not keep.any():
        raise ValueError(f"no returns on or after {start.date()}")
    first = int(np.argmax(keep))
    capital = result.initial_capital if first == 0 else float(result.equity.iloc[first - 1])
    trades = result.trades
    if len(trades):
        trades = trades[pd.DatetimeIndex(trades["date"]) >= start].reset_index(drop=True)
    return BacktestResult(
        gross_returns=result.gross_returns.iloc[first:],
        net_returns=result.net_returns.iloc[first:],
        weights=result.weights.iloc[first:],
        trades=trades,
        equity=result.equity.iloc[first:],
        meta={**result.meta, "initial_capital": capital, "report_start": str(start.date())},
    )


def reported_returns(result: BacktestResult) -> pd.Series:
    return result.net_returns.loc[report_start(result) :]


# ------------------------------------------------------------------ Sharpe tests


def _daily_sharpe(r: np.ndarray) -> float:
    sd = r.std(ddof=1)
    return 0.0 if sd == 0 or not np.isfinite(sd) else float(r.mean() / sd)


def annual_sharpe(r) -> float:
    """Annualised Sharpe of daily returns (0 for a series with no variance)."""
    return math.sqrt(TRADING_DAYS) * _daily_sharpe(np.asarray(r, dtype=float))


def paired_sharpe_test(flawed: pd.Series, fixed: pd.Series) -> dict[str, float]:
    """Memmel's (2003) test for the difference of two Sharpe ratios measured on the same
    days. A series with zero variance (never traded) has Sharpe 0 and no correlation."""
    a, b = flawed.align(fixed, join="inner")
    if len(a) < 30:
        raise ValueError("need at least 30 common days to compare Sharpe ratios")
    x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
    sa, sb = _daily_sharpe(x), _daily_sharpe(y)
    if x.std() > 0 and y.std() > 0:
        rho = float(np.corrcoef(x, y)[0, 1])
    else:
        rho = 0.0
    n = len(x)
    var = (2 - 2 * rho + 0.5 * (sa**2 + sb**2 - 2 * sa * sb * rho**2)) / n
    delta = math.sqrt(TRADING_DAYS) * (sa - sb)
    if abs(sa - sb) < 1e-12:  # the same Sharpe ratio (e.g. a rescaled copy)
        delta, z = 0.0, 0.0
    elif var <= 1e-15:  # identical risk but different mean: certain difference
        z = math.copysign(math.inf, sa - sb)
    else:
        z = (sa - sb) / math.sqrt(var)
    return {
        "metric": "sharpe",
        "test": "memmel_paired",
        "flawed": math.sqrt(TRADING_DAYS) * sa,
        "fixed": math.sqrt(TRADING_DAYS) * sb,
        "delta": delta,
        "z": z,
        "n_days": n,
        "correlation": rho,
    }


def unpaired_sharpe_test(flawed: pd.Series, fixed: pd.Series) -> dict[str, float]:
    """Two Sharpe ratios on different (possibly overlapping) periods, with Lo's (2002) i.i.d.
    standard errors added as if independent. Overlap makes the true variance smaller, so this
    is conservative (more pairs end up "low")."""
    x, y = flawed.to_numpy(dtype=float), fixed.to_numpy(dtype=float)
    if min(len(x), len(y)) < 30:
        raise ValueError("need at least 30 days in each period")
    sa, sb = _daily_sharpe(x), _daily_sharpe(y)
    var = (1 + 0.5 * sa**2) / len(x) + (1 + 0.5 * sb**2) / len(y)
    return {
        "metric": "sharpe",
        "test": "lo_unpaired",
        "flawed": math.sqrt(TRADING_DAYS) * sa,
        "fixed": math.sqrt(TRADING_DAYS) * sb,
        "delta": math.sqrt(TRADING_DAYS) * (sa - sb),
        "z": (sa - sb) / math.sqrt(var),
        "n_days": len(x),
        "n_days_fixed": len(y),
    }


def accuracy_test(
    acc_flawed: float, n_flawed: int, acc_fixed: float, n_fixed: int, horizon: int
) -> dict[str, float]:
    """Two-proportion z-test with each sample size divided by the label horizon (``horizon``-day
    forward labels overlap, so neighbouring labels are not independent)."""
    if horizon < 1 or n_flawed < 1 or n_fixed < 1:
        raise ValueError("sample sizes and horizon must be positive")
    na, nb = n_flawed / horizon, n_fixed / horizon
    pooled = (acc_flawed * na + acc_fixed * nb) / (na + nb)
    se = math.sqrt(max(pooled * (1 - pooled), 1e-12) * (1 / na + 1 / nb))
    return {
        "metric": "accuracy",
        "test": "two_proportion_overlap_adjusted",
        "flawed": acc_flawed,
        "fixed": acc_fixed,
        "delta": acc_flawed - acc_fixed,
        "z": (acc_flawed - acc_fixed) / se,
        "n_scored": n_flawed,
        "n_scored_fixed": n_fixed,
        "horizon": horizon,
    }


def paired_accuracy_test(
    correct_flawed: pd.Series, correct_fixed: pd.Series, lag: int
) -> dict[str, float]:
    """Accuracy difference of two models on the same days (``correct_*``: 1 where the
    prediction was right), with a Newey-West (Bartlett, ``lag``) standard error of the mean
    daily difference, because overlapping labels make neighbouring days dependent."""
    a, b = correct_flawed.align(correct_fixed, join="inner")
    if len(a) < 30:
        raise ValueError("need at least 30 common scored days")
    d = a.to_numpy(dtype=float) - b.to_numpy(dtype=float)
    n, mean = len(d), float(d.mean())
    e = d - mean
    var = float(e @ e) / n
    for k in range(1, min(lag, n - 1) + 1):
        var += 2 * (1 - k / (lag + 1)) * float(e[k:] @ e[:-k]) / n
    se = math.sqrt(max(var, 0.0) / n)
    if se == 0:
        z = 0.0 if mean == 0 else math.copysign(math.inf, mean)
    else:
        z = mean / se
    return {
        "metric": "accuracy",
        "test": "paired_newey_west",
        "flawed": float(a.mean()),
        "fixed": float(b.mean()),
        "delta": mean,
        "z": z,
        "n_common": n,
        "lag": lag,
    }


# ------------------------------------------------------------------ severity


EULER_GAMMA = 0.5772156649015329


def expected_max_sharpe(scores) -> dict[str, float]:
    """Expected maximum of N Sharpe estimates that differ only by noise (Bailey & Lopez de
    Prado 2014, the "SR0" of the deflated Sharpe ratio): ``sd * ((1 - g) * Z(1 - 1/N) +
    g * Z(1 - 1/(N e)))`` with ``sd`` the dispersion of the N trials' Sharpe ratios. NaN
    scores (grid points that never trade) are not trials. 0 with fewer than 2 trials."""
    from statistics import NormalDist

    vals = np.asarray([v for v in scores if v is not None and np.isfinite(v)], dtype=float)
    n = len(vals)
    if n < 2:
        return {"expected_inflation": 0.0, "n_trials": n, "trial_sd": 0.0}
    sd = float(vals.std(ddof=1))
    z = NormalDist().inv_cdf
    emax = (1 - EULER_GAMMA) * z(1 - 1 / n) + EULER_GAMMA * z(1 - 1 / (n * math.e))
    return {"expected_inflation": sd * emax, "n_trials": n, "trial_sd": sd}


def _graded(delta: float, z: float, low: float, high: float) -> str:
    """One-sided: only an overstated result (delta > 0) can be medium or high."""
    if not np.isfinite(delta) or z < Z_SIGNIFICANT or delta < low:
        return "low"
    return "high" if delta >= high else "medium"


def severity_from_effect(effect: dict[str, Any]) -> str:
    if effect.get("rule") == "selection":  # IN_SAMPLE_REPORT
        if not effect["flawed"] > 0:
            return "low"
        return _graded(effect["expected_inflation"], math.inf, SHARPE_LOW, SHARPE_HIGH)
    if effect["metric"] == "sharpe":
        return _graded(effect["delta"], effect["z"], SHARPE_LOW, SHARPE_HIGH)
    if effect["metric"] == "accuracy":
        return _graded(effect["delta"], effect["z"], ACCURACY_LOW, ACCURACY_HIGH)
    if effect["metric"] == "break_even_bps":
        return effect["severity"]
    raise ValueError(f"unknown effect metric {effect['metric']!r}")


def _spread_range(result: BacktestResult, prices: pd.DataFrame) -> tuple[tuple, float]:
    """Traded-value-weighted (low, point, high) half-spread in bps over the trades that have a
    spread estimate, and the share of traded value they cover. A ticker's first weeks after
    listing have no estimate yet (the estimators need a trailing window)."""
    tr = result.trades
    tickers = list(result.weights.columns)
    half = cached_spread_model(prices[prices.index.get_level_values("ticker").isin(tickers)]).half()
    key = pd.MultiIndex.from_arrays([pd.DatetimeIndex(tr["date"]), tr["ticker"]])
    w = np.abs(tr["traded_value"].to_numpy(dtype=float))
    vals = [f.stack(future_stack=True).reindex(key).to_numpy(dtype=float) for f in
            (half.low, half.point, half.high)]  # fmt: skip
    ok = np.isfinite(vals[0]) & np.isfinite(vals[1]) & np.isfinite(vals[2])
    if not ok.any():
        raise ValueError("no trade has a spread estimate")
    wk = w[ok]
    return tuple(float(1e4 * (wk @ v[ok]) / wk.sum()) for v in vals), float(wk.sum() / w.sum())


def cost_effect(
    cost_free: BacktestResult, prices: pd.DataFrame, fee_table: str = DEFAULT_FEE_TABLE
) -> dict[str, Any]:
    """COSTS_MISSING: break-even of the cost-free run (reported period) against the spread
    model's range plus fees for the same trades (section 5.2)."""
    r = restrict(cost_free)
    be = break_even_bps(r)
    out: dict[str, Any] = {
        "metric": "break_even_bps",
        "test": "cost_range",
        "break_even_bps": be,
        "annual_turnover": annual_turnover(r),
    }
    if len(r.trades) == 0 or not np.isfinite(be):
        return {**out, "cost_range_bps": [math.nan, math.nan], "severity": "low",
                "reason": "no trades in the reported period"}  # fmt: skip
    fees_ = fee_bps(r, prices, fee_table)
    (low, point, high), coverage = _spread_range(r, prices)
    low, point, high = low + fees_, point + fees_, high + fees_
    out.update(
        cost_range_bps=[low, high], cost_point_bps=point, fee_bps=fees_, spread_coverage=coverage
    )
    if be <= 0:
        return {**out, "severity": "low", "reason": "loses money before costs"}
    return {**out, "severity": cost_severity(be, low, high)}
