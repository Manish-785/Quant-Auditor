"""Spread model v1 (the design notes section 5.2, Layer 2): point estimate and range of each asset's
full bid-ask spread per day, point-in-time (every value on day t uses data up to t-1).

* **Point estimate.** EDGE on 1-minute bars (trailing 21-day median of daily estimates,
  floored at zero) where it exists (2016 onwards), else calibrated volatility-over-volume:
  ``VoV / vov_scale``. VoV with its published constant reads ~6x high on today's liquid
  US assets; ``vov_scale`` is fitted on 2016-2018 ticker-years against 1-minute EDGE and
  checked out of time on 2019-2025 (``scripts/calibrate_spread_model.py``).
* **Range.** Where both estimates exist, ``[min, max]`` of the two (wide where they
  disagree, e.g. 2022 or very liquid ETFs at EDGE's noise floor). Where only one exists,
  ``[x/2, 2x]`` (calibrated VoV is within 2x of 1-minute EDGE in ~70% of out-of-time cases).

Known assumption: ``vov_scale`` is a single constant fitted on 2016-2018 and applied to earlier
years too. It is a measurement constant, not day-by-day information, but it is later data used
for earlier dates; the design notes section 5.2 records this.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from auditor.costs.spreads import edge_1m_spread, vov_spread
from auditor.types import validate_prices

MODEL_NAME = "SPREAD-v1"
CALIBRATION_PATH = Path(__file__).resolve().parents[2] / "data" / "costs" / "spread_model_v1.json"
EDGE_WINDOW, VOV_WINDOW, BAND = 21, 63, 2.0


@dataclass(frozen=True)
class SpreadEstimate:
    """Full spreads (fractions), date x ticker, lagged one bar. ``source``: "edge_1m",
    "vov" or "" (no estimate)."""

    point: pd.DataFrame
    low: pd.DataFrame
    high: pd.DataFrame
    source: pd.DataFrame

    def half(self) -> SpreadEstimate:
        return SpreadEstimate(self.point / 2, self.low / 2, self.high / 2, self.source)


def load_calibration(path: str | Path | None = None) -> dict:
    path = Path(path if path is not None else CALIBRATION_PATH)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run `python scripts/calibrate_spread_model.py`")
    cal = json.loads(path.read_text())
    if not cal.get("vov_scale", 0) > 0:
        raise ValueError("calibration has no positive vov_scale")
    return cal


def fit_vov_scale(
    edge_daily: dict[str, pd.Series], vov_full: pd.DataFrame, fit_years=(2016, 2018)
) -> dict:
    """Fit ``vov_scale`` = median over ticker-years in ``fit_years`` of (median VoV / median
    1-minute EDGE), using ticker-years with a positive EDGE median; report out-of-time accuracy
    on later years. ``edge_daily``: ticker -> daily signed EDGE; ``vov_full``: date x ticker
    full-spread VoV (published constant)."""
    rows = []
    n_nonpositive = 0  # ticker-years at EDGE's noise floor (median <= 0): no ratio defined
    for t, e in edge_daily.items():
        if t not in vov_full:
            continue
        e = e.dropna()
        v = vov_full[t].reindex(e.index)  # same days as the EDGE estimates
        e_y = e.groupby(e.index.year).median()
        v_y = v.groupby(v.index.year).median()
        for y in e_y.index.intersection(v_y.index):
            if not np.isfinite(v_y[y]):
                continue
            if e_y[y] > 0:
                rows.append((t, int(y), float(e_y[y]), float(v_y[y])))
            else:
                n_nonpositive += 1
    df = pd.DataFrame(rows, columns=["ticker", "year", "edge", "vov"])
    fit = df[(df.year >= fit_years[0]) & (df.year <= fit_years[1])]
    test = df[df.year > fit_years[1]]
    if len(fit) < 10:
        raise ValueError(f"only {len(fit)} ticker-years to fit on")
    scale = float(np.median(fit.vov / fit.edge))
    err = np.log(test.vov / scale / test.edge)
    return {
        "model": MODEL_NAME,
        "vov_scale": round(scale, 4),
        "fit_years": list(fit_years),
        "n_fit_ticker_years": len(fit),
        "out_of_time": {
            "years": [int(test.year.min()), int(test.year.max())] if len(test) else None,
            "n_ticker_years": len(test),
            "median_abs_log_error": round(float(np.median(np.abs(err))), 4),
            "median_ratio": round(float(np.exp(np.median(err))), 4),
            "share_within_2x": round(float((np.abs(err) < np.log(BAND)).mean()), 4),
        },
        "excluded_nonpositive_edge_ticker_years": n_nonpositive,
        "note": "share_within_2x counts ticker-years with a positive EDGE median only; "
        "noise-floor ticker-years (tiny true spreads) are excluded, so it is optimistic",
    }


def spread_model(
    prices: pd.DataFrame, calibration: dict | None = None, cache_dir: str | Path | None = None
) -> SpreadEstimate:
    """Full-spread point estimate and range per ticker and day (see module docstring)."""
    validate_prices(prices)
    scale = (calibration or load_calibration())["vov_scale"]
    point, low, high, source = {}, {}, {}, {}
    for ticker, g in prices.groupby(level="ticker", sort=True):
        fields = ["open", "high", "low", "close", "volume"]
        fields += ["adj_factor"] if "adj_factor" in g.columns else []
        ohlc = g.droplevel("ticker")[fields].astype(float)
        ohlc.loc[ohlc["volume"] <= 0, ["open", "high", "low", "close"]] = np.nan
        vov = (vov_spread(ohlc, VOV_WINDOW) / scale).clip(lower=0)
        edge = edge_1m_spread(ticker, ohlc.index, EDGE_WINDOW, cache_dir)
        edge = pd.Series(np.nan, index=ohlc.index) if edge is None else edge.clip(lower=0)
        has_e, has_v = edge.notna(), vov.notna()
        p = edge.where(has_e, vov)
        lo = pd.Series(np.fmin(edge, vov), index=ohlc.index).where(has_e & has_v, p / BAND)
        hi = pd.Series(np.fmax(edge, vov), index=ohlc.index).where(has_e & has_v, p * BAND)
        src = pd.Series(np.where(has_e, "edge_1m", np.where(has_v, "vov", "")), index=ohlc.index)
        point[ticker], low[ticker], high[ticker] = p.shift(1), lo.shift(1), hi.shift(1)
        source[ticker] = src.shift(1).fillna("")
    frames = [pd.DataFrame(d).sort_index().rename_axis("date") for d in (point, low, high, source)]
    frames[3] = frames[3].fillna("")
    return SpreadEstimate(*frames)
