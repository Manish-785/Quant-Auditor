"""How much the cost model's uncertainty matters: re-derive the section 5.2 cost severity with
the spread estimate scaled by 0.5x and 2x and record whether the label changes. Fees (Layer 3)
are exact rules from dated schedules, so they are added unscaled."""

from __future__ import annotations

import pandas as pd

from auditor.costs.fees import DEFAULT_FEE_TABLE, fee_bps
from auditor.costs.model import cost_severity, spread_model_range_bps
from auditor.metrics import annual_turnover, break_even_bps
from auditor.types import BacktestResult

FACTORS = (0.5, 1.0, 2.0)


def severity_under_scaling(
    break_even: float, low: float, high: float, factors=FACTORS, fixed: float = 0.0
) -> dict[float, str]:
    """Severity with the spread range ``[low, high]`` scaled by each factor, plus ``fixed``
    (fees) unscaled."""
    return {f: cost_severity(break_even, low * f + fixed, high * f + fixed) for f in factors}


def sensitivity_row(
    result: BacktestResult, prices: pd.DataFrame, fee_table: str | None = DEFAULT_FEE_TABLE
) -> dict:
    """Break-even, the spread-model range, fees, and the severity at each scaling factor for
    one backtest (``result`` should be a cost-free run; break-even uses gross returns)."""
    be = break_even_bps(result)
    if len(result.trades) == 0:
        low = point = high = fees_ = float("nan")
        sev = {f: "low" for f in FACTORS}
    else:
        low, point, high = spread_model_range_bps(result, prices)
        fees_ = fee_bps(result, prices, fee_table) if fee_table else 0.0
        sev = severity_under_scaling(be, low, high, fixed=fees_)
    return {
        "break_even_bps": be,
        "annual_turnover": annual_turnover(result),
        "spread_low_bps": low,
        "spread_point_bps": point,
        "spread_high_bps": high,
        "fee_bps": fees_,
        **{f"severity_x{f:g}": s for f, s in sev.items()},
        "flips": len(set(sev.values())) > 1,
    }
