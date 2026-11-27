"""Cost model (the design notes section 5.2).

* Layer 1, break-even cost: :func:`auditor.metrics.break_even_bps` (re-exported here).
* Layer 2, point-in-time spreads: :func:`half_spread` (EDGE, Corwin-Schultz; lagged one bar).
* Layer 3, dated fee table: :func:`fees` (SEC Section 31, FINRA TAF, IBKR Pro Fixed).
* Severity: :func:`cost_range_bps` and :func:`cost_severity`.

All spread estimates are point-in-time: the value used on day t depends on data up to t-1.
"""

from __future__ import annotations

from auditor.costs.fees import DEFAULT_FEE_TABLE, fee_bps, fee_breakdown, fees, make_fee_fn
from auditor.costs.model import (
    NO_COST,
    SPREAD_MODEL,
    CostModel,
    cost_model_name,
    cost_per_side,
    cost_range_bps,
    cost_severity,
    fee_fn_for,
    flat_cost_model,
    flat_cost_per_side,
    parse_cost_model,
    spread_model_range_bps,
    traded_cost_bps,
)
from auditor.costs.spreads import ESTIMATORS, half_spread
from auditor.metrics import break_even_bps

__all__ = [
    "ESTIMATORS",
    "NO_COST",
    "SPREAD_MODEL",
    "CostModel",
    "DEFAULT_FEE_TABLE",
    "fee_bps",
    "fee_breakdown",
    "fee_fn_for",
    "make_fee_fn",
    "break_even_bps",
    "cost_model_name",
    "cost_per_side",
    "cost_range_bps",
    "cost_severity",
    "fees",
    "flat_cost_model",
    "flat_cost_per_side",
    "half_spread",
    "parse_cost_model",
    "spread_model_range_bps",
    "traded_cost_bps",
]
