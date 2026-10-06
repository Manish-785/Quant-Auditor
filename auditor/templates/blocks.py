"""Code blocks shared by all templates: data loading, the pandas backtest cell (fill timing
and costs, as slots) and the report cell.

Fill timing in the code mirrors :mod:`auditor.engine`:

* ``same_close``: ``position = weights.shift(1)`` times close-to-close returns, i.e. filled at
  the close the signal was computed from (the SAME_BAR_FILL flaw);
* ``next_close``: ``weights.shift(2)``;
* ``next_open``: filled at the next open; the overnight move is earned at the old position.

``signal_lag`` (a diagnostic knob) adds its extra bars to the shift, so code and twin agree.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from auditor.costs import parse_cost_model

IMPORTS = "import numpy as np\nimport pandas as pd\n"

REPORT = """# %% report
sharpe = np.sqrt(252) * net_returns.mean() / net_returns.std()
total_return = (1 + net_returns).prod() - 1
print(f"Sharpe: {sharpe:.2f}  Total return: {total_return:.1%}")
"""


def load_single(extra: str = "") -> str:
    return (
        'close = prices["close"].unstack()[TICKER].loc[START:END]\n'
        'open_ = prices["open"].unstack()[TICKER].loc[START:END]\n' + extra
    )


def load_multi(columns: str = "TICKERS", dropna: bool = False) -> str:
    tail = ".dropna()" if dropna else ""
    return (
        f'close = prices["close"].unstack()[{columns}].loc[START:END]{tail}\n'
        f'open_ = prices["open"].unstack()[{columns}].loc[START:END].reindex(close.index)\n'
    )


def fill_slot(multi: bool):
    agg = ".sum(axis=1)" if multi else ""

    def slot(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
        fill, extra = knobs["fill"], int(knobs["signal_lag"])
        if fill in ("same_close", "next_close"):
            lag = (1 if fill == "same_close" else 2) + extra
            return (
                f"position = weights.shift({lag}).fillna(0.0)\n"
                f"gross_returns = (position * (close / close.shift(1) - 1)){agg}.fillna(0.0)"
            )
        lag = 1 + extra
        if multi:
            return (
                f"position = weights.shift({lag}).fillna(0.0)\n"
                "overnight = (position.shift(1) * (open_ / close.shift(1) - 1)).sum(axis=1)\n"
                "intraday = (position * (close / open_ - 1)).sum(axis=1)\n"
                "gross_returns = ((1 + overnight) * (1 + intraday) - 1).fillna(0.0)"
            )
        return (
            f"position = weights.shift({lag}).fillna(0.0)\n"
            "overnight = position.shift(1) * (open_ / close.shift(1) - 1)\n"
            "intraday = position * (close / open_ - 1)\n"
            "gross_returns = ((1 + overnight) * (1 + intraday) - 1).fillna(0.0)"
        )

    return slot


def cost_slot(multi: bool):
    agg = ".sum(axis=1)" if multi else ""

    def slot(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
        cm = parse_cost_model(knobs["cost_model"])
        if cm.is_free:
            return "net_returns = gross_returns"
        if cm.flat_bps is None:
            # spread/fee models are applied by the engine; the code names the model it uses
            return (
                f'COST_MODEL = "{knobs["cost_model"]}"\n'
                f"turnover = position.diff().abs(){agg}.fillna(0.0)\n"
                "net_returns = gross_returns - cost_per_side(COST_MODEL, prices) * turnover"
            )
        return (
            f"COST_BPS = {cm.flat_bps:g}\n"
            f"turnover = position.diff().abs(){agg}.fillna(0.0)\n"
            "net_returns = gross_returns - COST_BPS / 10_000 * turnover"
        )

    return slot


def backtest_cell() -> str:
    return "# %% backtest\n#@slot fill\n#@slot costs\n"


def compose(header: str, signal: str) -> str:
    """Full template source: imports + header (constants, loading) + the three cells."""
    return "\n".join(
        [
            header.strip("\n"),
            "",
            "# %% signal",
            signal.strip("\n"),
            "",
            backtest_cell(),
            REPORT,
        ]
    )


def shared_slots(multi: bool) -> dict:
    return {"fill": fill_slot(multi), "costs": cost_slot(multi)}
