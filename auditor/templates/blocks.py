"""Code blocks shared by all templates: data loading, the optional parameter search, the pandas
backtest cell (fill timing and costs, as slots) and the report cell.

Fill timing in the code mirrors :mod:`auditor.engine`:

* ``same_close``: ``position = weights.shift(1)`` times close-to-close returns, i.e. filled at
  the close the signal was computed from (the SAME_BAR_FILL flaw);
* ``next_close``: ``weights.shift(2)``;
* ``next_open``: filled at the next open; the overnight move is earned at the old position.

``signal_lag`` (a diagnostic knob) adds its extra bars to the shift, so code and twin agree.

Missing costs (COSTS_MISSING) come in three code forms, chosen per instance by the
``NO_COST_FORM`` parameter, as seen in the audited notebooks: no cost line at all
(``"absent"``), a cost constant set to zero (``"zero"``), or costs computed but never subtracted
(``"unused"``, only with the ``"named"`` cost style, where clean code also names ``costs``).

Parameter search (IN_SAMPLE_REPORT): instances with ``OPTIMIZE`` pick their parameters from a
grid by the Sharpe ratio of a quick pandas backtest. Clean code searches only data before
``SPLIT_DATE`` and reports only after it (knob ``oos_start``); the flawed code searches and
reports the whole sample (``oos_start=None``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from auditor.costs import parse_cost_model

IMPORTS = "import numpy as np\nimport pandas as pd\n"

COST_STYLES = ("inline", "named")
NO_COST_FORMS = {"inline": ("absent", "zero"), "named": ("absent", "zero", "unused")}

REPORT = """# %% report
#@slot report
sharpe = np.sqrt(252) * report_returns.mean() / report_returns.std()
total_return = (1 + report_returns).prod() - 1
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
        style = params.get("COST_STYLE", "inline")
        turnover = f"turnover = position.diff().abs(){agg}.fillna(0.0)\n"
        if cm.is_free:
            form = params.get("NO_COST_FORM", "absent")
            if form == "absent":
                return "net_returns = gross_returns"
            if form == "zero":
                return "COST_BPS = 0\n" + turnover + _subtract(style)
            if form == "unused":
                if style != "named":
                    raise ValueError("the 'unused' missing-cost form needs COST_STYLE='named'")
                bps = params.get("UNUSED_COST_BPS", 5)
                return (
                    f"COST_BPS = {bps:g}\n" + turnover + "costs = COST_BPS / 10_000 * turnover\n"
                    "net_returns = gross_returns"
                )
            raise ValueError(f"unknown NO_COST_FORM {form!r}")
        if cm.flat_bps is None:
            # spread/fee models are applied by the engine; the code names the model it uses
            return (
                f'COST_MODEL = "{knobs["cost_model"]}"\n'
                + turnover
                + "net_returns = gross_returns - cost_per_side(COST_MODEL, prices) * turnover"
            )
        return f"COST_BPS = {cm.flat_bps:g}\n" + turnover + _subtract(style)

    return slot


def _subtract(style: str) -> str:
    if style == "named":
        return "costs = COST_BPS / 10_000 * turnover\nnet_returns = gross_returns - costs"
    if style == "inline":
        return "net_returns = gross_returns - COST_BPS / 10_000 * turnover"
    raise ValueError(f"unknown COST_STYLE {style!r}")


def backtest_cell() -> str:
    return "# %% backtest\n#@slot fill\n#@slot costs\n"


def compose(header: str, signal: str, report: str = REPORT) -> str:
    """Full template source: imports + header (constants, loading) + the cells."""
    return "\n".join(
        [header.strip("\n"), "", "# %% signal", signal.strip("\n"), "", backtest_cell(), report]
    )


def shared_slots(multi: bool) -> dict:
    return {"fill": fill_slot(multi), "costs": cost_slot(multi)}


def strategy_source(
    params: Mapping[str, Any],
    *,
    header: str,
    load: str,
    constants: str,
    grid: str,
    function: str,
    call: str,
    names: str,
    multi: bool,
) -> str:
    """Source of a non-ML template: header constants, ``make_weights`` (the signal logic as a
    function of its tunable parameters), then either fixed parameters or a grid search."""
    optimize = bool(params.get("OPTIMIZE"))
    head = header.rstrip("\n") + "\n" + (grid if optimize else constants) + "\n" + load
    signal = function.strip("\n") + "\n\n\n"
    if optimize:
        signal += search_cell(multi, names) + "\n"
    return compose(head, signal + call)


# Look-ahead forms that see only one bar ahead. A decision at t filled at the next close
# earns the return from t+1 to t+2, so these forms only matter with same-close or next-open
# fills: bug injection pairs them with ``fill="next_open"``.
ONE_BAR_FORMS = frozenset({"neg_shift", "diff_typo"})


def lookahead_form(params: Mapping[str, Any], knobs: Mapping[str, Any], forms: tuple) -> str:
    """The injected look-ahead form for this instance, or ``""`` when ``lookahead`` is off."""
    if not knobs["lookahead"]:
        return ""
    form = params["LOOKAHEAD_FORM"]
    if form not in forms:
        raise ValueError(f"unknown LOOKAHEAD_FORM {form!r}; expected one of {forms}")
    return form


# ------------------------------------------------------------------ parameter search


def search_cell(multi: bool, names: str) -> str:
    """The parameter-search cell: a quick next-close pandas backtest scores every grid point;
    the ``search`` slot sets the data searched (``search_close``)."""
    agg = ".sum(axis=1)" if multi else ""
    return f"""# %% parameter search
def quick_sharpe(weights, px):
    pnl = (weights.shift(2) * (px / px.shift(1) - 1)){agg}.fillna(0.0)
    return np.sqrt(252) * pnl.mean() / pnl.std()


#@slot search
scores = {{p: quick_sharpe(make_weights(search_close, *p), search_close) for p in GRID}}
{names} = max(GRID, key=lambda p: np.nan_to_num(scores[p], nan=-np.inf))
"""


def search_slot(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
    oos = knobs["oos_start"]
    if oos is None:
        return "search_close = close"
    return f'SPLIT_DATE = "{oos}"\nsearch_close = close[close.index < SPLIT_DATE]'


def report_slot(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
    oos = knobs["oos_start"]
    if oos is None:
        return "report_returns = net_returns"
    if params.get("OPTIMIZE"):
        return "report_returns = net_returns.loc[SPLIT_DATE:]"
    return f'report_returns = net_returns.loc["{oos}":]'


def grid_line(names: tuple[str, ...], values: Mapping[str, tuple]) -> str:
    """``GRID = [(a, b) for a in (...) for b in (...)]`` over the named parameters."""
    loops = " ".join(f"for {n.lower()} in {_tuple(values[n])}" for n in names)
    return f"GRID = [({', '.join(n.lower() for n in names)}) {loops}]"


def grid_list(names: tuple[str, ...], points: tuple[tuple, ...]) -> str:
    """``GRID = [(a, b), ...]`` for grids that are not a product (e.g. RSI entry levels that
    depend on the window)."""
    del names  # the order of ``points`` follows ``names``; kept for a uniform call
    return "GRID = [" + ", ".join("(" + ", ".join(repr(v) for v in pt) + ")" for pt in points) + "]"


def _tuple(vals: tuple) -> str:
    return "(" + ", ".join(repr(v) for v in vals) + ("," if len(vals) == 1 else "") + ")"
