"""Cross-sectional templates on ETF universes: momentum ranking and low volatility.

Both rank assets at each month end and hold the picks (equal weight) from the first trading
day after the month-end label until the next ranking.
"""

from __future__ import annotations

from auditor.templates.base import Template, random_period
from auditor.templates.blocks import IMPORTS, compose, load_multi, shared_slots
from auditor.universe import ETF_UNIVERSES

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


def _universe_knob(params):
    return {"universe": list(params["UNIVERSE"])}


def _tickers(params, knobs):
    return list(knobs["universe"])


def _base_params(rng, data_start, data_end):
    name = str(rng.choice(sorted(ETF_UNIVERSES)))
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "UNIVERSE_NAME": name,
        "UNIVERSE": list(ETF_UNIVERSES[name]),
        "START": start,
        "END": end,
    }


def _slots():
    return {**shared_slots(multi=True), "universe": _universe_slot}


# ---------------------------------------------------------------- momentum

MOMENTUM_SIGNAL = """
month_end = close.resample("ME").last()
momentum = month_end.shift(${SKIP}) / month_end.shift(${LOOKBACK}) - 1
rank = momentum.rank(axis=1, ascending=False)
picks = (rank <= ${TOP_K}).astype(float)
target = picks.div(picks.sum(axis=1), axis=0).fillna(0.0)
weights = target.reindex(close.index, method="ffill").fillna(0.0)
"""


def _momentum_params(rng, data_start, data_end):
    p = _base_params(rng, data_start, data_end)
    p.update(
        LOOKBACK=int(rng.choice([3, 6, 9, 12])),
        SKIP=int(rng.choice([0, 1])),
        TOP_K=int(rng.choice([2, 3, 4])),
    )
    return p


MOMENTUM = Template(
    name="momentum",
    family="cross_sectional",
    source=compose(HEADER + load_multi(), MOMENTUM_SIGNAL),
    slots=_slots(),
    sample_params=_momentum_params,
    family_knobs=_universe_knob,
    tickers=_tickers,
    bug_types=BUGS,
)

# ---------------------------------------------------------------- low volatility

LOW_VOL_SIGNAL = """
daily_ret = close / close.shift(1) - 1
volatility = daily_ret.rolling(${VOL_WINDOW}).std()
month_end_vol = volatility.resample("ME").last()
rank = month_end_vol.rank(axis=1)
picks = (rank <= ${BOTTOM_K}).astype(float)
target = picks.div(picks.sum(axis=1), axis=0).fillna(0.0)
weights = target.reindex(close.index, method="ffill").fillna(0.0)
"""


def _low_vol_params(rng, data_start, data_end):
    p = _base_params(rng, data_start, data_end)
    p.update(VOL_WINDOW=int(rng.choice([21, 63, 126])), BOTTOM_K=int(rng.choice([2, 3, 4])))
    return p


LOW_VOL = Template(
    name="low_vol",
    family="cross_sectional",
    source=compose(HEADER + load_multi(), LOW_VOL_SIGNAL),
    slots=_slots(),
    sample_params=_low_vol_params,
    family_knobs=_universe_knob,
    tickers=_tickers,
    bug_types=BUGS,
)
