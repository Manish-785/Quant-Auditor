"""Cross-sectional templates on ETF or 2005-large-cap universes: momentum ranking, low volatility
and short-term reversal.

Momentum and low volatility rank assets at each month end and hold the picks (equal weight)
from the first trading day after the month-end label until the next ranking. Short-term
reversal ranks every day on the last few days' returns and buys the losers (and, long/short,
sells the winners): a fast, high-turnover strategy, so timing and cost flaws matter.
"""

from __future__ import annotations

from functools import partial

from auditor.templates.base import Template, random_period, search_knob, style_params
from auditor.templates.blocks import (
    IMPORTS,
    grid_line,
    load_multi,
    lookahead_form,
    report_slot,
    search_slot,
    shared_slots,
    strategy_source,
)
from auditor.universe import CLEAN_UNIVERSES

BUGS = (
    "COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT", "IN_SAMPLE_REPORT", "HINDSIGHT_UNIVERSE",
)  # fmt: skip

HEADER = (
    IMPORTS
    + """
#@slot universe
START, END = "${START}", "${END}"
"""
)


def _universe_slot(params, knobs):
    return f"TICKERS = {list(knobs['universe'])!r}"


def _family_knobs(params):
    return {"universe": list(params["UNIVERSE"]), **search_knob(params)}


def _tickers(params, knobs):
    return list(knobs["universe"])


def _base_params(rng, data_start, data_end):
    name = str(rng.choice(sorted(CLEAN_UNIVERSES)))
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "UNIVERSE_NAME": name,
        "UNIVERSE": list(CLEAN_UNIVERSES[name]),
        "START": start,
        "END": end,
    }


def _slots(lookahead):
    return {
        **shared_slots(multi=True),
        "universe": _universe_slot,
        "lookahead": lookahead,
        "search": search_slot,
        "report": report_slot,
    }


MONTHLY_LOOKAHEAD = ("bfill", "shift_back")


def _monthly_hold(params, knobs):
    """Daily weights from month-end targets. Look-ahead forms: back-filling (each day gets the
    coming month end's ranking) or shifting the targets back one month."""
    form = lookahead_form(params, knobs, MONTHLY_LOOKAHEAD)
    if form == "bfill":
        return 'weights = target.reindex(close.index, method="bfill").fillna(0.0)'
    if form == "shift_back":
        return 'weights = target.shift(-1).reindex(close.index, method="ffill").fillna(0.0)'
    return 'weights = target.reindex(close.index, method="ffill").fillna(0.0)'


def _source(function, constants, grid, call, names):
    return partial(
        strategy_source,
        header=HEADER,
        load=load_multi(),
        constants=constants,
        grid=grid,
        function=function,
        call=call,
        names=names,
        multi=True,
    )


# ---------------------------------------------------------------- momentum

MOMENTUM_FUNCTION = """
def make_weights(close, lookback, top_k):
    month_end = close.resample("ME").last()
    momentum = month_end.shift(${SKIP}) / month_end.shift(lookback) - 1
    rank = momentum.rank(axis=1, ascending=False)
    picks = (rank <= top_k).astype(float)
    target = picks.div(picks.sum(axis=1), axis=0).fillna(0.0)
    #@slot lookahead
    return weights
"""
MOMENTUM_GRID = {"LOOKBACK": (3, 6, 12), "TOP_K": (2, 3)}


def _momentum_params(rng, data_start, data_end):
    p = _base_params(rng, data_start, data_end)
    p.update(
        LOOKBACK=int(rng.choice([3, 6, 9, 12])),
        SKIP=int(rng.choice([0, 1])),
        TOP_K=int(rng.choice([2, 3, 4])),
        **style_params(rng, MONTHLY_LOOKAHEAD, (p["START"], p["END"])),
    )
    return p


MOMENTUM = Template(
    name="momentum",
    family="cross_sectional",
    source=_source(
        MOMENTUM_FUNCTION,
        "LOOKBACK, TOP_K = ${LOOKBACK}, ${TOP_K}",
        grid_line(("LOOKBACK", "TOP_K"), MOMENTUM_GRID),
        "weights = make_weights(close, LOOKBACK, TOP_K)",
        "LOOKBACK, TOP_K",
    ),
    slots=_slots(_monthly_hold),
    sample_params=_momentum_params,
    family_knobs=_family_knobs,
    tickers=_tickers,
    bug_types=BUGS,
)

# ---------------------------------------------------------------- low volatility

LOW_VOL_FUNCTION = """
def make_weights(close, vol_window, bottom_k):
    daily_ret = close / close.shift(1) - 1
    volatility = daily_ret.rolling(vol_window).std()
    month_end_vol = volatility.resample("ME").last()
    rank = month_end_vol.rank(axis=1)
    picks = (rank <= bottom_k).astype(float)
    target = picks.div(picks.sum(axis=1), axis=0).fillna(0.0)
    #@slot lookahead
    return weights
"""
LOW_VOL_GRID = {"VOL_WINDOW": (21, 63, 126), "BOTTOM_K": (2, 3)}


def _low_vol_params(rng, data_start, data_end):
    p = _base_params(rng, data_start, data_end)
    p.update(
        VOL_WINDOW=int(rng.choice([21, 63, 126])),
        BOTTOM_K=int(rng.choice([2, 3, 4])),
        **style_params(rng, MONTHLY_LOOKAHEAD, (p["START"], p["END"])),
    )
    return p


LOW_VOL = Template(
    name="low_vol",
    family="cross_sectional",
    source=_source(
        LOW_VOL_FUNCTION,
        "VOL_WINDOW, BOTTOM_K = ${VOL_WINDOW}, ${BOTTOM_K}",
        grid_line(("VOL_WINDOW", "BOTTOM_K"), LOW_VOL_GRID),
        "weights = make_weights(close, VOL_WINDOW, BOTTOM_K)",
        "VOL_WINDOW, BOTTOM_K",
    ),
    slots=_slots(_monthly_hold),
    sample_params=_low_vol_params,
    family_knobs=_family_knobs,
    tickers=_tickers,
    bug_types=BUGS,
)

# ---------------------------------------------------------------- short-term reversal

REVERSAL_LOOKAHEAD = ("neg_shift",)


def _reversal_function(params):
    if params["LONG_SHORT"]:
        tail = (
            "    count = past_ret.notna().sum(axis=1)\n"
            "    shorts = rank.gt(count - k, axis=0).astype(float)\n"
            "    weights = (longs - shorts) / k\n"
        )
    else:
        tail = "    weights = longs / k\n"
    return (
        "def make_weights(close, lookback, k):\n"
        "    #@slot lookahead\n"
        '    rank = past_ret.rank(axis=1, method="first")\n'
        "    longs = (rank <= k).astype(float)\n"
        + tail
        + "    return weights.where(past_ret.notna(), 0.0)\n"
    )


def _reversal_lookahead(params, knobs):
    if lookahead_form(params, knobs, REVERSAL_LOOKAHEAD) == "neg_shift":
        return "past_ret = (close / close.shift(lookback) - 1).shift(-1)"
    return "past_ret = close / close.shift(lookback) - 1"


REVERSAL_GRID = {"LOOKBACK": (1, 2, 3, 5), "K": (1, 2, 3)}


def _reversal_params(rng, data_start, data_end):
    p = _base_params(rng, data_start, data_end)
    p.update(
        LOOKBACK=int(rng.choice([1, 2, 3, 5])),
        K=int(rng.choice([1, 2, 3])),
        LONG_SHORT=bool(rng.random() < 0.5),
        **style_params(rng, REVERSAL_LOOKAHEAD, (p["START"], p["END"])),
    )
    return p


def _reversal_source(params):
    return strategy_source(
        params,
        header=HEADER,
        load=load_multi(),
        constants="LOOKBACK, K = ${LOOKBACK}, ${K}",
        grid=grid_line(("LOOKBACK", "K"), REVERSAL_GRID),
        function=_reversal_function(params),
        call="weights = make_weights(close, LOOKBACK, K)",
        names="LOOKBACK, K",
        multi=True,
    )


REVERSAL = Template(
    name="reversal",
    family="cross_sectional",
    source=_reversal_source,
    slots=_slots(_reversal_lookahead),
    sample_params=_reversal_params,
    family_knobs=_family_knobs,
    tickers=_tickers,
    # Not LOOKAHEAD_SHIFT: leaking the ranking return makes a contrarian strategy worse (it
    # buys tomorrow's losers), and with next-close fills it equals a same-bar fill.
    bug_types=tuple(b for b in BUGS if b != "LOOKAHEAD_SHIFT"),
)
