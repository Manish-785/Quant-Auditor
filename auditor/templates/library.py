"""Library-style single-asset templates: the backtest cell uses ``backtesting.py``
(``Strategy`` / ``Backtest``), the library most of the audited notebooks use, instead of the
vectorised pandas cell (the design notes 5.3, second code style).

The signal logic is the same as :mod:`.single_asset` (``make_weights``, the look-ahead forms
and the optional parameter search are shared), so the twin and every diagnostic work as for
the pandas templates; only the code that turns ``weights`` into returns differs. Positions
are long-only (a ``buy`` / ``close`` strategy, as in the library's examples): with long-only
targets ``backtesting.py`` and the twin agree to about 0.005 Sharpe (a short held without
rebalancing drifts, which the twin's tolerance band trades back; the library does not).

Fill timing (slot ``fill``) maps onto the library's ``trade_on_close``:

* ``next_open``: ``trade_on_close=False`` (the library default), an order placed in ``next``
  fills at the next bar's open;
* ``same_close``: ``trade_on_close=True`` on the bar's own signal, i.e. filled at the close the
  signal was computed from (the SAME_BAR_FILL flaw);
* ``next_close``: ``trade_on_close=True`` on the previous bar's signal.

Costs (slot ``costs``) are the ``commission`` argument (a fraction of the traded value, per
side). The missing-cost forms: ``commission`` not passed (the library default is 0,
``"absent"``), passed as zero (``"zero"``), or defined and never passed (``"unused"``, named
style only).
"""

from __future__ import annotations

from collections.abc import Mapping
from functools import partial
from typing import Any

from auditor.costs import parse_cost_model
from auditor.templates.base import Template, random_period, search_knob, style_params
from auditor.templates.blocks import (
    IMPORTS,
    REPORT,
    grid_line,
    grid_list,
    report_slot,
    search_cell,
    search_slot,
)
from auditor.templates.single_asset import (
    MA_FUNCTION,
    MA_GRID,
    MA_LOOKAHEAD,
    RSI_ENTRY,
    RSI_FUNCTION,
    RSI_GRID,
    RSI_LOOKAHEAD,
    _ma_lookahead,
    _rsi_lookahead,
    _single_tickers,
)
from auditor.universe import SINGLE_ASSET

BUGS = ("COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT", "IN_SAMPLE_REPORT")
CASH = 100_000  # the twin's DEFAULT_CAPITAL

HEADER = (
    IMPORTS
    + """from backtesting import Backtest, Strategy

TICKER = "${TICKER}"
START, END = "${START}", "${END}"
"""
)

LOAD = """data = prices.xs(TICKER, level="ticker").loc[START:END]
data = data.rename(columns=str.capitalize)[["Open", "High", "Low", "Close", "Volume"]]
close = data["Close"]
"""

BACKTEST = """# %% backtest
#@slot fill


class TargetPosition(Strategy):
    def init(self):
        self.target = self.I(lambda: signal.to_numpy(), name="target")

    def next(self):
        if self.target[-1] > 0 and not self.position:
            self.buy()
        elif self.target[-1] <= 0 and self.position:
            self.position.close()


#@slot costs
stats = bt.run()
net_returns = stats["_equity_curve"]["Equity"].pct_change().fillna(0.0)
"""


def fill_slot(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
    fill, extra = knobs["fill"], int(knobs["signal_lag"])
    lag = extra + (1 if fill == "next_close" else 0)
    signal = f"signal = weights.shift({lag}).fillna(0.0)" if lag else "signal = weights"
    return f"{signal}\nTRADE_ON_CLOSE = {fill != 'next_open'}"


def _call(commission: str | None) -> str:
    # No finalize_trades=True on purpose: a position still open at the end is marked to market
    # in the equity curve (which the twin is checked against); only backtesting.py's trade-count
    # statistics leave it out, and its "Some trades remain open" warning is expected.
    kw = f"commission={commission}, " if commission is not None else ""
    return (f"bt = Backtest(data, TargetPosition, cash={CASH:_}, {kw}"
            "trade_on_close=TRADE_ON_CLOSE)")  # fmt: skip


def cost_slot(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
    cm = parse_cost_model(knobs["cost_model"])
    style = params.get("COST_STYLE", "inline")
    if cm.is_free:
        form = params.get("NO_COST_FORM", "absent")
        if form == "absent":
            return _call(None)
        if form == "zero":
            return "COMMISSION = 0\n" + _call("COMMISSION") if style == "named" else _call("0.0")
        if form == "unused":
            if style != "named":
                raise ValueError("the 'unused' missing-cost form needs COST_STYLE='named'")
            bps = params.get("UNUSED_COST_BPS", 5)
            return f"COMMISSION = {bps / 10_000!r}\n" + _call(None)
        raise ValueError(f"unknown NO_COST_FORM {form!r}")
    if cm.flat_bps is None:  # spread/fee models: applied by the twin; never in an item's code
        return f'COST_MODEL = "{knobs["cost_model"]}"\n' + _call(
            "cost_per_side(COST_MODEL, prices).mean()"
        )
    rate = repr(cm.flat_bps / 10_000)
    return f"COMMISSION = {rate}\n" + _call("COMMISSION") if style == "named" else _call(rate)


def _slots(lookahead):
    return {"fill": fill_slot, "costs": cost_slot, "lookahead": lookahead,
            "search": search_slot, "report": report_slot}  # fmt: skip


def library_source(params: Mapping[str, Any], *, constants: str, grid: str, function: str,
                   call: str, names: str) -> str:  # fmt: skip
    optimize = bool(params.get("OPTIMIZE"))
    head = HEADER.rstrip("\n") + "\n" + (grid if optimize else constants) + "\n" + LOAD
    signal = function.strip("\n") + "\n\n\n"
    if optimize:
        signal += search_cell(False, names) + "\n"
    return "\n".join([head.strip("\n"), "", "# %% signal", (signal + call).strip("\n"), "",
                      BACKTEST, REPORT])  # fmt: skip


# ---------------------------------------------------------------- MA crossover (long-only)


def _ma_params(rng, data_start, data_end):
    fast = int(rng.choice([5, 10, 20, 50]))
    slow = int(rng.choice([s for s in (50, 100, 150, 200) if s >= 2 * fast]))
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "TICKER": str(rng.choice(SINGLE_ASSET)),
        "START": start,
        "END": end,
        "FAST": fast,
        "SLOW": slow,
        "SHORT_WEIGHT": 0.0,
        **style_params(rng, MA_LOOKAHEAD, (start, end)),
    }


MA_CROSSOVER_LIB = Template(
    name="ma_crossover_lib",
    family="single_asset",
    source=partial(
        library_source,
        constants="FAST, SLOW = ${FAST}, ${SLOW}",
        grid=grid_line(("FAST", "SLOW"), MA_GRID),
        function=MA_FUNCTION,
        call="weights = make_weights(close, FAST, SLOW)",
        names="FAST, SLOW",
    ),
    slots=_slots(_ma_lookahead),
    sample_params=_ma_params,
    family_knobs=search_knob,
    tickers=_single_tickers,
    bug_types=BUGS,
    code_style="library",
)

# ---------------------------------------------------------------- RSI mean reversion


def _rsi_params(rng, data_start, data_end):
    window = int(rng.choice(sorted(RSI_ENTRY)))
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "TICKER": str(rng.choice(SINGLE_ASSET)),
        "START": start,
        "END": end,
        "RSI_WINDOW": window,
        "ENTRY": int(rng.choice(RSI_ENTRY[window])),
        "EXIT": int(rng.choice([50, 60, 70])),
        **style_params(rng, RSI_LOOKAHEAD, (start, end)),
    }


RSI_REVERSION_LIB = Template(
    name="rsi_reversion_lib",
    family="single_asset",
    source=partial(
        library_source,
        constants="RSI_WINDOW, ENTRY = ${RSI_WINDOW}, ${ENTRY}",
        grid=grid_list(("RSI_WINDOW", "ENTRY"), RSI_GRID),
        function=RSI_FUNCTION,
        call="weights = make_weights(close, RSI_WINDOW, ENTRY)",
        names="RSI_WINDOW, ENTRY",
    ),
    slots=_slots(_rsi_lookahead),
    sample_params=_rsi_params,
    family_knobs=search_knob,
    tickers=_single_tickers,
    bug_types=BUGS,
    code_style="library",
)
