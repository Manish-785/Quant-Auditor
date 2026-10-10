"""Cost-model names, the per-side cost they imply, and the section 5.2 cost range and severity.

Names (also the ``cost_model`` knob and ``evidence.cost_model``):

* ``"none"``: no costs;
* ``"flat-<x>bps"``: x basis points per side on every trade;
* ``"<EST>-<w>d-lag1"`` with EST in EDGE1M (1-minute EDGE, 2016+), VOV (volatility over
  volume), EDGE / CS (daily-bar EDGE / Corwin-Schultz; biased high on liquid assets, kept for
  comparison): half the estimated spread per side, per asset and day, from a ``w``-day
  trailing window lagged one bar (:mod:`auditor.costs.spreads`);
* ``"... + fees-vYYYY.MM"``: plus SEC section 31, FINRA TAF and IBKR Pro Fixed commission from
  the dated fee table ``data/fees/fees-vYYYY.MM.json`` (:mod:`auditor.costs.fees`); fees are
  charged in dollars per trade through the engine's ``fee_fn``, not as bps per side.
"""

from __future__ import annotations

import logging
import math
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from auditor.costs.spreads import half_spread
from auditor.types import BacktestResult

log = logging.getLogger(__name__)

NO_COST = "none"
SPREAD_MODEL = "SPREAD-v1"
_LABEL = {"edge": "EDGE", "corwin_schultz": "CS", "vov": "VOV", "edge_1m": "EDGE1M"}
_ESTIMATOR = {v: k for k, v in _LABEL.items()}
_FLAT = re.compile(r"^flat-(\d+(?:\.\d+)?)bps$")
_SPREAD = re.compile(r"^(EDGE1M|EDGE|CS|VOV)-(\d+)d-lag1$")
_FEES = re.compile(r"^fees-v\d{4}\.\d{2}$")


@dataclass(frozen=True)
class CostModel:
    flat_bps: float | None = None
    estimator: str | None = None
    window: int | None = None
    fee_table: str | None = None
    spread_model: str | None = None  # e.g. "SPREAD-v1"

    @property
    def is_free(self) -> bool:
        return (
            self.flat_bps is None
            and self.estimator is None
            and self.fee_table is None
            and self.spread_model is None
        )


def cost_model_name(estimator: str | None, window: int, fee_table_version: str | None) -> str:
    """Canonical name, e.g. ``"EDGE-21d-lag1 + fees-v2026.10"``; ``(None, 0, None)`` is "none"."""
    parts = []
    if estimator is not None:
        parts.append(f"{_LABEL[estimator]}-{window}d-lag1")
    if fee_table_version is not None:
        if not _FEES.match(fee_table_version):
            raise ValueError("fee table versions look like 'fees-v2026.10'")
        parts.append(fee_table_version)
    return " + ".join(parts) if parts else NO_COST


def flat_cost_model(bps: float) -> str:
    if bps < 0:
        raise ValueError("bps must be >= 0")
    text = f"{float(bps):.10f}".rstrip("0").rstrip(".")  # never "1e-05" (the parser's form)
    if float(text) != float(bps):
        raise ValueError(f"{bps} bps has more than 10 decimals")
    return f"flat-{text}bps"


def parse_cost_model(name: str) -> CostModel:
    if name == NO_COST:
        return CostModel()
    flat = estimator = window = fees = model = None
    for part in (p.strip() for p in name.split("+")):
        if part == SPREAD_MODEL:
            model = part
        elif m := _FLAT.match(part):
            flat = float(m.group(1))
        elif m := _SPREAD.match(part):
            estimator, window = _ESTIMATOR[m.group(1)], int(m.group(2))
        elif _FEES.match(part):
            if fees is not None:
                raise ValueError(f"two fee tables in {name!r}")
            fees = part
        else:
            raise ValueError(f"unknown cost model part {part!r} in {name!r}")
    if sum(x is not None for x in (flat, estimator, model)) > 1:
        raise ValueError("use one of: a flat cost, a spread estimator, the spread model")
    return CostModel(flat, estimator, window, fees, model)


def flat_cost_per_side(cost_model: str) -> float | None:
    """Per-side fraction for ``"none"`` (None) or ``"flat-<x>bps"``; anything else raises."""
    cm = parse_cost_model(cost_model)
    if cm.estimator is not None or cm.fee_table is not None or cm.spread_model is not None:
        raise ValueError(f"{cost_model!r} is not a flat cost model")
    return None if cm.flat_bps is None else cm.flat_bps / 1e4


_CACHE: OrderedDict = OrderedDict()


def _fingerprint(prices: pd.DataFrame) -> int:
    """Content hash of every column and the index (a perturbed price must never hit the cache)."""
    return int(pd.util.hash_pandas_object(prices, index=True).sum())


def _intraday_signature() -> tuple:
    from auditor.costs import spreads

    d = Path(spreads.EDGE_1M_DIR)
    if not d.exists():
        return (str(d),)
    return (str(d), tuple((p.name, p.stat().st_mtime_ns) for p in sorted(d.glob("*.parquet"))))


def cached_half_spread(prices: pd.DataFrame, estimator: str, window: int) -> pd.DataFrame:
    sig = _intraday_signature() if estimator == "edge_1m" else ()
    key = (_fingerprint(prices), estimator, window, sig)
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    hs = half_spread(prices, estimator, window)
    _CACHE[key] = hs
    if len(_CACHE) > 64:
        _CACHE.popitem(last=False)
    return hs


def cost_per_side(cost_model: str, prices: pd.DataFrame) -> float | pd.DataFrame | None:
    """The proportional per-side cost the engine charges for ``cost_model`` (``prices``: the
    traded assets, full history, so estimates exist before the backtest starts). Fixed fees
    from a fee table are charged separately through :func:`fee_fn_for`."""
    cm = parse_cost_model(cost_model)
    if cm.spread_model is not None:
        return _fill_new_listings(cached_spread_model(prices).half().point)
    if cm.estimator is not None:
        return cached_half_spread(prices, cm.estimator, cm.window)
    return None if cm.flat_bps is None else cm.flat_bps / 1e4


def _fill_new_listings(per_side: pd.DataFrame) -> pd.DataFrame:
    """A ticker's first weeks after listing have no spread estimate yet (trailing windows).
    The engine refuses to trade without one, so those cells get the highest estimate among
    the other assets that day (a conservative, point-in-time fill); days where no asset has
    an estimate stay missing. Logged when it happens."""
    missing = per_side.isna() & per_side.notna().any(axis=1).to_numpy()[:, None]
    if not missing.to_numpy().any():
        return per_side
    log.info("spread model: %d asset-days without an estimate filled with that day's maximum",
             int(missing.to_numpy().sum()))  # fmt: skip
    return per_side.mask(missing, per_side.max(axis=1), axis=0)


# ------------------------------------------------------------------ cost range and severity


def traded_cost_bps(result: BacktestResult, per_side: pd.DataFrame) -> float:
    """Traded-value-weighted per-side cost (bps) of ``result``'s trades under ``per_side``
    (date x ticker fractions). NaN if there are no trades; an error if a trade has no estimate."""
    tr = result.trades
    if len(tr) == 0:
        return float("nan")
    stacked = per_side.stack(future_stack=True)
    c = stacked.reindex(pd.MultiIndex.from_arrays([pd.DatetimeIndex(tr["date"]), tr["ticker"]]))
    c = c.to_numpy(dtype=float)
    if np.isnan(c).any():
        raise ValueError("some trades have no cost estimate (warm-up or missing bars)")
    w = np.abs(tr["traded_value"].to_numpy(dtype=float))
    return float(1e4 * (w @ c) / w.sum())


def fee_fn_for(cost_model: str, prices: pd.DataFrame):
    """The engine ``fee_fn`` for ``cost_model``'s fee table (None if it has none)."""
    cm = parse_cost_model(cost_model)
    if cm.fee_table is None:
        return None
    from auditor.costs.fees import make_fee_fn

    return make_fee_fn(cm.fee_table, prices)


def cached_spread_model(prices: pd.DataFrame):
    from auditor.costs.spread_model import load_calibration, spread_model

    cal = load_calibration()
    key = (_fingerprint(prices), SPREAD_MODEL, cal["vov_scale"], _intraday_signature())
    if key in _CACHE:
        _CACHE.move_to_end(key)
        return _CACHE[key]
    est = spread_model(prices, cal)
    _CACHE[key] = est
    if len(_CACHE) > 64:
        _CACHE.popitem(last=False)
    return est


def spread_model_range_bps(
    result: BacktestResult, prices: pd.DataFrame, fee_bps: float = 0.0
) -> tuple[float, float, float]:
    """Section 5.2 cost range from spread model v1: traded-value-weighted per-side cost
    ``(low, point, high)`` in bps for ``result``'s trades, each plus ``fee_bps``."""
    tickers = list(result.weights.columns)
    px = prices[prices.index.get_level_values("ticker").isin(tickers)]
    half = cached_spread_model(px).half()
    low, point, high = (traded_cost_bps(result, f) for f in (half.low, half.point, half.high))
    return low + fee_bps, point + fee_bps, high + fee_bps


def cost_range_bps(
    result: BacktestResult,
    prices: pd.DataFrame,
    estimators: tuple[tuple[str, int], ...],
    fee_bps: float = 0.0,
) -> tuple[float, float]:
    """``[low, high]`` per-side cost (bps): the lowest and highest traded-value-weighted cost
    over ``estimators`` (``(name, window)`` pairs), each plus ``fee_bps``.

    Superseded for labels by :func:`spread_model_range_bps` (spread model v1: 1-minute EDGE
    where it exists, VoV with its measured error otherwise); daily-bar estimators overstate
    liquid-asset spreads. Kept for comparing estimators.
    """
    tickers = list(result.weights.columns)
    px = prices[prices.index.get_level_values("ticker").isin(tickers)]
    est = [traded_cost_bps(result, cached_half_spread(px, e, w)) for e, w in estimators]
    return min(est) + fee_bps, max(est) + fee_bps


def cost_severity(break_even_bps: float, low: float, high: float) -> str:
    """Section 5.2: high if break-even < low; medium if inside [low, high]; low above high.
    A strategy that never trades (NaN break-even) has no cost exposure, and one that loses
    money before costs (break-even <= 0) cannot be made to look worse by costs: both "low"."""
    if low > high:
        raise ValueError("cost range must be [low, high]")
    if math.isnan(break_even_bps) or break_even_bps <= 0:
        return "low"
    if break_even_bps < low:
        return "high"
    return "medium" if break_even_bps <= high else "low"
