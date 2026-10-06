"""How much the cost model's uncertainty matters: re-derive the section 5.2 cost severity with
all costs scaled by 0.5x and 2x and record whether the label changes."""

from __future__ import annotations

import pandas as pd

from auditor.costs.model import cost_severity, spread_model_range_bps
from auditor.metrics import annual_turnover, break_even_bps
from auditor.types import BacktestResult

FACTORS = (0.5, 1.0, 2.0)


def severity_under_scaling(
    break_even: float, low: float, high: float, factors=FACTORS
) -> dict[float, str]:
    return {f: cost_severity(break_even, low * f, high * f) for f in factors}


def sensitivity_row(result: BacktestResult, prices: pd.DataFrame, fee_bps: float = 0.0) -> dict:
    """Break-even, the spread-model cost range and the severity at each scaling factor for one
    backtest (``result`` should be a cost-free run; break-even uses gross returns)."""
    be = break_even_bps(result)
    if len(result.trades) == 0:
        low = point = high = float("nan")
        sev = {f: "low" for f in FACTORS}
    else:
        low, point, high = spread_model_range_bps(result, prices, fee_bps)
        sev = severity_under_scaling(be, low, high)
    return {
        "break_even_bps": be,
        "annual_turnover": annual_turnover(result),
        "cost_low_bps": low,
        "cost_point_bps": point,
        "cost_high_bps": high,
        **{f"severity_x{f:g}": s for f, s in sev.items()},
        "flips": len(set(sev.values())) > 1,
    }
