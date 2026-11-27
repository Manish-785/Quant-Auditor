"""How much a Sharpe ratio can be trusted (the design notes section 6.4).

All Sharpe ratios here are **per period** (daily for our backtests), not annualised, because
that is how the formulas are written; ``annualise`` converts for display.

* :func:`probabilistic_sharpe_ratio` (Bailey & Lopez de Prado 2012): the probability that the
  true Sharpe ratio exceeds a benchmark ``sr_star``, given the observed one, the track record
  length ``T`` and the skewness and kurtosis of the returns:
  ``PSR = Phi((SR - SR*) * sqrt(T - 1) / sqrt(1 - g3 * SR + (g4 - 1) / 4 * SR^2))``, with
  ``g4`` the (non-excess) kurtosis, 3 for normal returns.
* :func:`expected_max_sharpe` (the "SR0" of the deflated Sharpe ratio, Bailey & Lopez de Prado
  2014): the expected best Sharpe ratio among ``N`` trials whose true Sharpe is zero and whose
  estimates vary with variance ``V``:
  ``SR0 = sqrt(V) * ((1 - gamma) * Z^-1(1 - 1/N) + gamma * Z^-1(1 - 1/(N e)))``.
* :func:`deflated_sharpe_ratio`: the PSR with ``SR* = SR0``. Paper example (tested): N = 100,
  V = 1/2 annualised, SR = 2.5 annualised over T = 1250 days with skew -3 and kurtosis 10
  gives SR0 = 0.1132 per day and DSR = 0.9004 (250 days a year in the paper).
* :func:`min_track_record_length` (Bailey & Lopez de Prado 2012): the number of periods
  needed for PSR to reach ``1 - alpha``.

Moments: mean and standard deviation as in :mod:`auditor.metrics` (sample std, ddof=1);
skewness and kurtosis are the population moment ratios used in the papers
(``m3 / m2^1.5``, ``m4 / m2^2``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from statistics import NormalDist

import numpy as np
import pandas as pd

from auditor.types import TRADING_DAYS

EULER_GAMMA = 0.5772156649015329
_N = NormalDist()


def annualise(sr: float, periods: int = TRADING_DAYS) -> float:
    return sr * math.sqrt(periods)


def moments(returns: pd.Series | np.ndarray) -> dict[str, float]:
    """Per-period Sharpe ratio, length, skewness and (non-excess) kurtosis of ``returns``."""
    r = np.asarray(returns, dtype=float)
    if r.size < 3:
        raise ValueError("need at least 3 returns")
    if not np.isfinite(r).all():
        raise ValueError("returns contain NaN or inf")
    sd = r.std(ddof=1)
    if sd == 0:
        raise ValueError("returns have no variance; the Sharpe ratio is undefined")
    c = r - r.mean()
    m2 = float(np.mean(c**2))
    return {
        "sharpe": float(r.mean() / sd),
        "n": int(r.size),
        "skew": float(np.mean(c**3) / m2**1.5),
        "kurtosis": float(np.mean(c**4) / m2**2),
    }


def _sr_variance_factor(sr: float, skew: float, kurtosis: float) -> float:
    """``1 - g3 * SR + (g4 - 1) / 4 * SR^2``: (T - 1) times the variance of the SR estimate."""
    return 1.0 - skew * sr + (kurtosis - 1.0) / 4.0 * sr**2


def psr_from_moments(
    sr: float, n: int, skew: float = 0.0, kurtosis: float = 3.0, sr_star: float = 0.0
) -> float:
    """PSR from the moments directly (per-period ``sr`` and ``sr_star``)."""
    if n < 2:
        raise ValueError("need at least 2 periods")
    v = _sr_variance_factor(sr, skew, kurtosis)
    if not v > 0:
        return math.nan  # extreme moments: the approximation breaks down
    return _N.cdf((sr - sr_star) * math.sqrt(n - 1) / math.sqrt(v))


def probabilistic_sharpe_ratio(returns, sr_star: float = 0.0) -> float:
    m = moments(returns)
    return psr_from_moments(m["sharpe"], m["n"], m["skew"], m["kurtosis"], sr_star)


def expected_max_sharpe(n_trials: int, trial_variance: float) -> float:
    """SR0: expected maximum of ``n_trials`` Sharpe estimates with true Sharpe 0 and variance
    ``trial_variance`` (same units as the variance: per period). 0 for fewer than 2 trials."""
    if n_trials < 2:
        return 0.0
    if trial_variance < 0:
        raise ValueError("trial_variance must be >= 0")
    z = _N.inv_cdf
    e_max = (1 - EULER_GAMMA) * z(1 - 1 / n_trials) + EULER_GAMMA * z(1 - 1 / (n_trials * math.e))
    return math.sqrt(trial_variance) * e_max


def trials_from_sharpes(
    trial_sharpes: Sequence[float], periods: int = TRADING_DAYS, annualised: bool = True
) -> tuple[int, float]:
    """``(N, V)`` from the Sharpe ratios of all trials (NaN = a trial that never traded, not
    counted). ``annualised=True`` converts annualised Sharpe ratios to per-period first.
    V uses the sample variance (ddof=1), as :func:`auditor.inject.effects.expected_max_sharpe`."""
    vals = np.asarray([v for v in trial_sharpes if v is not None and np.isfinite(v)], dtype=float)
    if annualised:
        vals = vals / math.sqrt(periods)
    n = int(vals.size)
    return n, float(vals.var(ddof=1)) if n >= 2 else 0.0


def deflated_sharpe_ratio(returns, n_trials: int, trial_variance: float) -> dict[str, float]:
    """DSR of ``returns`` (per period) after ``n_trials`` trials with per-period Sharpe variance
    ``trial_variance``. Returns ``{"dsr", "sr0", "psr", "sharpe", ...}``."""
    m = moments(returns)
    sr0 = expected_max_sharpe(n_trials, trial_variance)
    return {
        "dsr": psr_from_moments(m["sharpe"], m["n"], m["skew"], m["kurtosis"], sr0),
        "sr0": sr0,
        "psr": psr_from_moments(m["sharpe"], m["n"], m["skew"], m["kurtosis"], 0.0),
        "n_trials": int(n_trials),
        "trial_variance": float(trial_variance),
        **m,
    }


def min_track_record_length(
    sr: float, skew: float = 0.0, kurtosis: float = 3.0, sr_star: float = 0.0,
    alpha: float = 0.05,
) -> float:  # fmt: skip
    """Periods needed for PSR(sr_star) >= 1 - alpha at the observed moments; inf if
    ``sr <= sr_star``."""
    if sr <= sr_star:
        return math.inf
    v = _sr_variance_factor(sr, skew, kurtosis)
    if not v > 0:
        return math.nan
    return 1.0 + v * (_N.inv_cdf(1 - alpha) / (sr - sr_star)) ** 2
