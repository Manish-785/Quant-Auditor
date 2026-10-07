"""Single-asset technical templates: MA crossover and RSI mean reversion."""

from __future__ import annotations

from functools import partial

from auditor.templates.base import Template, random_period, search_knob, style_params
from auditor.templates.blocks import (
    IMPORTS,
    grid_line,
    grid_list,
    load_single,
    lookahead_form,
    report_slot,
    search_slot,
    shared_slots,
    strategy_source,
)
from auditor.universe import SINGLE_ASSET

BUGS = ("COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT", "IN_SAMPLE_REPORT")

HEADER = (
    IMPORTS
    + """
TICKER = "${TICKER}"
START, END = "${START}", "${END}"
"""
)


def _single_tickers(params, knobs):
    return [params["TICKER"]]


def _slots(lookahead):
    return {
        **shared_slots(multi=False),
        "lookahead": lookahead,
        "search": search_slot,
        "report": report_slot,
    }


# ---------------------------------------------------------------- MA crossover

MA_FUNCTION = """
def make_weights(close, fast, slow):
    #@slot lookahead
    signal = np.where(fast_ma > slow_ma, 1.0, ${SHORT_WEIGHT})
    return pd.Series(signal, index=close.index).where(slow_ma.notna(), 0.0)
"""
MA_GRID = {"FAST": (5, 10, 20), "SLOW": (50, 100, 200)}
MA_LOOKAHEAD = ("center",)


def _ma_lookahead(params, knobs):
    center = lookahead_form(params, knobs, MA_LOOKAHEAD) == "center"
    fast = "close.rolling(fast, center=True).mean()" if center else "close.rolling(fast).mean()"
    return f"fast_ma = {fast}\nslow_ma = close.rolling(slow).mean()"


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
        "SHORT_WEIGHT": float(rng.choice([0.0, -1.0])),
        **style_params(rng, MA_LOOKAHEAD, (start, end)),
    }


MA_CROSSOVER = Template(
    name="ma_crossover",
    family="single_asset",
    source=partial(
        strategy_source,
        header=HEADER,
        load=load_single(),
        constants="FAST, SLOW = ${FAST}, ${SLOW}",
        grid=grid_line(("FAST", "SLOW"), MA_GRID),
        function=MA_FUNCTION,
        call="weights = make_weights(close, FAST, SLOW)",
        names="FAST, SLOW",
        multi=False,
    ),
    slots=_slots(_ma_lookahead),
    sample_params=_ma_params,
    family_knobs=search_knob,
    tickers=_single_tickers,
    bug_types=BUGS,
)

# ---------------------------------------------------------------- RSI mean reversion

RSI_FUNCTION = """
def make_weights(close, window, entry):
    #@slot lookahead
    rsi = 100 - 100 / (1 + avg_gain / avg_loss)
    state = pd.Series(np.nan, index=close.index)
    state[rsi < entry] = 1.0
    state[rsi > ${EXIT}] = 0.0
    return state.ffill().fillna(0.0)
"""
# ``close.diff(-1)`` (a sign typo for ``diff(1)``) makes each change look one day ahead. A
# centred window or ``.shift(-1)`` would also look ahead, but for a contrarian rule they make
# results worse (they buy into the coming fall), and a flaw that hurts is rarely left in a
# published notebook.
RSI_LOOKAHEAD = ("diff_typo",)

# Oversold thresholds scale with the window: short RSIs swing to extremes, RSI(14) rarely
# drops below 25 on a broad ETF (RSI(14) < 10 never triggered on SPY-like data).
RSI_ENTRY = {2: (5, 10, 15), 5: (15, 20, 25), 7: (20, 25, 30), 14: (25, 30, 35)}
RSI_GRID = ((2, 10), (2, 15), (5, 20), (5, 25), (14, 25), (14, 30))


def _rsi_lookahead(params, knobs):
    typo = lookahead_form(params, knobs, RSI_LOOKAHEAD) == "diff_typo"
    return (
        f"change = close.diff({'-1' if typo else ''})\n"
        "avg_gain = change.clip(lower=0).rolling(window).mean()\n"
        "avg_loss = (-change.clip(upper=0)).rolling(window).mean()"
    )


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


RSI_REVERSION = Template(
    name="rsi_reversion",
    family="single_asset",
    source=partial(
        strategy_source,
        header=HEADER,
        load=load_single(),
        constants="RSI_WINDOW, ENTRY = ${RSI_WINDOW}, ${ENTRY}",
        grid=grid_list(("RSI_WINDOW", "ENTRY"), RSI_GRID),
        function=RSI_FUNCTION,
        call="weights = make_weights(close, RSI_WINDOW, ENTRY)",
        names="RSI_WINDOW, ENTRY",
        multi=False,
    ),
    slots=_slots(_rsi_lookahead),
    sample_params=_rsi_params,
    family_knobs=search_knob,
    tickers=_single_tickers,
    bug_types=BUGS,
)
