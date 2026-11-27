"""Fama-French factor regressions (the design notes section 6.4).

Is the strategy's return just exposure to known factors? Regress its daily excess return on
the Fama-French five factors (market, size, value, profitability, investment; Fama & French
2015) plus momentum (Carhart 1997), from Kenneth French's data library, with Newey-West
(1987) standard errors (Bartlett kernel, lag ``floor(4 * (T/100)^(2/9))`` by default, no
small-sample correction). The intercept ``alpha`` is the return not explained by the
factors; ``alpha_annual = 252 * alpha``.

**Excess return.** Our engine earns nothing on cash, so a portfolio with weights ``w`` earns
``sum(w_i r_i)``; had idle cash earned the risk-free rate ``rf``, its return over ``rf`` would
be ``sum(w_i r_i) - (sum w_i) * rf``. :func:`excess_returns` subtracts ``net exposure * rf``
when the weights are known (a dollar-neutral long-short strategy then subtracts nothing),
else plain ``rf``.

**Data.** ``scripts/download_ff_factors.py`` (run where the library is reachable) writes
``data/factors/ff_factors_daily.csv`` (percent, as published) and a manifest with the
download date and file hashes; the factor data version is reported with every regression.
French revises the files when CRSP is updated, so commit the CSV and keep one version per
experiment.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from auditor.types import TRADING_DAYS

FACTORS_DIR = Path(__file__).resolve().parents[2] / "data" / "factors"
FACTORS_PATH = FACTORS_DIR / "ff_factors_daily.csv"
MANIFEST_PATH = FACTORS_DIR / "manifest.json"
FF5 = ("mkt_rf", "smb", "hml", "rmw", "cma")
FF5_MOM = (*FF5, "mom")
COLUMN_NAMES = {"Mkt-RF": "mkt_rf", "SMB": "smb", "HML": "hml", "RMW": "rmw", "CMA": "cma",
                "RF": "rf", "Mom": "mom", "WML": "mom", "UMD": "mom"}  # fmt: skip
MISSING_CODES = (-99.99, -999.0)
MIN_DAYS = 252


def parse_french_csv(text: str) -> pd.DataFrame:
    """Parse one daily table from a Kenneth French CSV file: free text, then a header line
    starting with a comma (``,Mkt-RF,SMB,...``), then ``YYYYMMDD, v1, v2, ...`` rows, then
    free text again. Values stay in percent. Raises if the layout is not found."""
    lines = text.splitlines()
    head = next((i for i, ln in enumerate(lines) if ln.strip().startswith(",")), None)
    if head is None:
        raise ValueError("no header line starting with ',' found")
    names = [c.strip() for c in lines[head].strip().split(",")[1:]]
    unknown = [c for c in names if c not in COLUMN_NAMES]
    if unknown:
        raise ValueError(f"unexpected columns {unknown}")
    rows = []
    for ln in lines[head + 1 :]:
        parts = [p.strip() for p in ln.split(",")]
        if not (len(parts[0]) == 8 and parts[0].isdigit()):
            if rows:
                break  # end of the daily table
            continue
        if len(parts) != len(names) + 1:
            raise ValueError(f"row with {len(parts)} fields: {ln!r}")
        rows.append([parts[0], *(float(p) for p in parts[1:])])
    if not rows:
        raise ValueError("no data rows found")
    df = pd.DataFrame(rows, columns=["date", *[COLUMN_NAMES[c] for c in names]])
    df["date"] = pd.to_datetime(df["date"], format="%Y%m%d")
    df = df.set_index("date")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("dates are not sorted and unique")
    return df.mask(df.isin(MISSING_CODES))


def load_factors(path: str | Path = FACTORS_PATH) -> pd.DataFrame:
    """Daily factors as **decimal** returns (percent / 100), indexed by date; ``attrs``
    carries the data version."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found; run scripts/download_ff_factors.py where the Kenneth French "
            "data library is reachable"
        )
    df = pd.read_csv(path, parse_dates=["date"], index_col="date")
    missing = [c for c in (*FF5_MOM, "rf") if c not in df.columns]
    if missing:
        raise ValueError(f"factor file lacks {missing}")
    out = df[[*FF5_MOM, "rf"]].astype(float) / 100.0
    manifest = path.parent / MANIFEST_PATH.name
    version = f"FF5+MOM daily to {out.index[-1].date()}"
    if manifest.exists():
        downloaded = json.loads(manifest.read_text()).get("downloaded_utc", "unknown")
        version += f" (downloaded {str(downloaded)[:10]})"
    out.attrs["version"] = version
    return out


def newey_west_lag(n: int) -> int:
    return int(math.floor(4 * (n / 100) ** (2 / 9)))


def ols_newey_west(y: np.ndarray, x: np.ndarray, lag: int) -> dict[str, np.ndarray]:
    """OLS of ``y`` on ``x`` (``x`` already holds the constant) with the Newey-West HAC
    covariance ``(X'X)^-1 S (X'X)^-1``, ``S = sum_l w_l sum_t u_t u_{t-l}'`` (both signs),
    ``u_t = x_t e_t``, ``w_l = 1 - l/(lag+1)``. ``lag=0`` gives White's HC0."""
    y, x = np.asarray(y, dtype=float), np.asarray(x, dtype=float)
    n, k = x.shape
    if n <= k:
        raise ValueError("more regressors than observations")
    xtx_inv = np.linalg.inv(x.T @ x)
    beta = xtx_inv @ x.T @ y
    e = y - x @ beta
    u = x * e[:, None]
    s = u.T @ u
    for lag_ in range(1, lag + 1):
        g = u[lag_:].T @ u[:-lag_]
        s += (1 - lag_ / (lag + 1)) * (g + g.T)
    cov = xtx_inv @ s @ xtx_inv
    ss_res, ss_tot = float(e @ e), float(((y - y.mean()) ** 2).sum())
    return {"beta": beta, "se": np.sqrt(np.diag(cov)), "cov": cov,
            "r2": 1 - ss_res / ss_tot if ss_tot > 0 else math.nan}  # fmt: skip


def excess_returns(
    returns: pd.Series, rf: pd.Series, weights: pd.DataFrame | None = None
) -> tuple[pd.Series, str]:
    """``returns - net_exposure * rf`` when ``weights`` are given, else ``returns - rf``
    (on the common dates). ``weights`` are end-of-day positions (:mod:`auditor.types`), so
    the exposure during day t is the previous day's row."""
    r, f = returns.align(rf, join="inner")
    if weights is None:
        return r - f, "minus rf"
    exposure = weights.sum(axis=1).reindex(r.index).shift(1).fillna(0.0)
    return r - exposure * f, "minus net exposure x rf"


def factor_regression(
    returns: pd.Series,
    factors: pd.DataFrame | None = None,
    weights: pd.DataFrame | None = None,
    names: tuple[str, ...] = FF5_MOM,
    lag: int | None = None,
) -> dict[str, Any]:
    """Regress the strategy's excess return on ``names`` (decimal factor returns from
    :func:`load_factors`). Needs >= 252 common days, and factor data for >= 95% of the
    strategy's days (otherwise the factor file is probably too old)."""
    factors = load_factors() if factors is None else factors
    y, how = excess_returns(returns, factors["rf"], weights)
    data = pd.concat([y.rename("y"), factors[list(names)]], axis=1, join="inner").dropna()
    if len(data) < MIN_DAYS:
        raise ValueError(f"only {len(data)} days with factor data; need {MIN_DAYS}")
    coverage = len(data) / len(returns)
    if coverage < 0.95:
        raise ValueError(
            f"factor data covers {coverage:.0%} of the strategy's days; update the factor file"
        )
    n = len(data)
    lag = newey_west_lag(n) if lag is None else int(lag)
    x = np.column_stack([np.ones(n), data[list(names)].to_numpy()])
    fit = ols_newey_west(data["y"].to_numpy(), x, lag)
    b, se = fit["beta"], fit["se"]
    t = np.divide(b, se, out=np.full_like(b, np.nan), where=se > 0)
    return {
        "factor_data": factors.attrs.get("version", "unversioned"),
        "factors": list(names),
        "excess_return": how,
        "start": str(data.index[0].date()),
        "end": str(data.index[-1].date()),
        "n_days": n,
        "coverage": coverage,
        "newey_west_lag": lag,
        "alpha_daily": float(b[0]),
        "alpha_annual": float(TRADING_DAYS * b[0]),
        "alpha_t": float(t[0]),
        "betas": {f: {"beta": float(b[i + 1]), "t": float(t[i + 1])} for i, f in enumerate(names)},
        "r2": fit["r2"],
    }
