"""Cost model (context.md section 5.2). Interface only; implementations land in week 1 step 4.

All spread estimates are point-in-time: the value used on day t depends on data up to t-1.
"""

from __future__ import annotations

import re
from typing import Literal

import pandas as pd

from auditor.metrics import break_even_bps

__all__ = [
    "half_spread",
    "fees",
    "break_even_bps",
    "cost_model_name",
    "flat_cost_model",
    "flat_cost_per_side",
]

Estimator = Literal["edge", "corwin_schultz"]
_ESTIMATOR_LABEL = {"edge": "EDGE", "corwin_schultz": "CS"}


def cost_model_name(estimator: Estimator | None, window: int, fee_table_version: str | None) -> str:
    """Canonical ``evidence.cost_model`` string, e.g. ``"EDGE-21d-lag1 + fees-v2026.10"``.

    ``cost_model_name(None, 0, None) == "none"`` (both runs cost-free).
    """
    parts = []
    if estimator is not None:
        parts.append(f"{_ESTIMATOR_LABEL[estimator]}-{window}d-lag1")
    if fee_table_version is not None:
        if not fee_table_version.startswith("fees-v"):
            raise ValueError("fee table versions look like 'fees-v2026.10'")
        parts.append(fee_table_version)
    return " + ".join(parts) if parts else "none"


_FLAT = re.compile(r"^flat-(\d+(?:\.\d+)?)bps$")


def flat_cost_model(bps: float) -> str:
    """Name of a flat per-side cost, e.g. ``flat_cost_model(5) == "flat-5bps"``."""
    if bps < 0:
        raise ValueError("bps must be >= 0")
    return f"flat-{bps:g}bps"


def flat_cost_per_side(cost_model: str) -> float | None:
    """Per-side cost fraction for ``"none"`` (None) or ``"flat-<x>bps"`` (x / 1e4)."""
    if cost_model == "none":
        return None
    m = _FLAT.match(cost_model)
    if m is None:
        raise ValueError(
            f"cost model {cost_model!r} is not runnable yet; use 'none' or 'flat-<x>bps' "
            "(spread + fee models arrive with the cost model, week 1 step 4)"
        )
    return float(m.group(1)) / 1e4


def half_spread(
    prices: pd.DataFrame, estimator: Estimator = "edge", window: int = 21
) -> pd.DataFrame:
    """Per-side cost as a fraction (half the estimated spread), date x ticker, lagged one bar.

    Negative / missing estimates are floored at zero and logged, never dropped.
    """
    raise NotImplementedError("week 1 step 4: cost model")


def fees(trades: pd.DataFrame, fee_table_version: str) -> pd.Series:
    """Regulatory + broker fees in dollars per trade row (SEC §31 and FINRA TAF on sells only),
    applied with the rates in force on each trade date."""
    raise NotImplementedError("week 1 step 4: cost model")
