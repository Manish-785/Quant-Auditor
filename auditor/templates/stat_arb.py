"""Stat-arb / normalization templates: pairs z-score, volatility targeting and z-score
reversion.

Each estimates a parameter from data (hedge ratio; volatility-regime mean and std; the scale
of price deviations). The clean version estimates it point-in-time (expanding window);
``fit_window="full"`` uses the whole sample (the FULL_SAMPLE_FIT flaw). Z-score reversion
trades a single asset's short-term deviations from its moving average: a fast strategy.
"""

from __future__ import annotations

from functools import partial

from auditor.templates.base import Template, random_period, search_knob, style_params
from auditor.templates.blocks import (
    IMPORTS,
    grid_line,
    load_multi,
    load_single,
    lookahead_form,
    report_slot,
    search_slot,
    shared_slots,
    strategy_source,
)
from auditor.universe import PAIRS, SINGLE_ASSET

BUGS = (
    "COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT", "IN_SAMPLE_REPORT", "FULL_SAMPLE_FIT",
)  # fmt: skip
CENTER = ("center",)


def _family_knobs(params):
    return {"fit_window": "expanding", **search_knob(params)}


def _slots(multi, **extra):
    return {
        **shared_slots(multi=multi),
        "search": search_slot,
        "report": report_slot,
        **extra,
    }


def _roll(params, knobs, window):
    center = lookahead_form(params, knobs, CENTER) == "center"
    return f"rolling({window}, center=True)" if center else f"rolling({window})"


# ---------------------------------------------------------------- pairs z-score

PAIRS_HEADER = (
    IMPORTS
    + """
TICKER_A, TICKER_B = "${TICKER_A}", "${TICKER_B}"
START, END = "${START}", "${END}"
"""
)

PAIRS_FUNCTION = """
def make_weights(close, z_window, entry_z):
    log_a = np.log(close[TICKER_A])
    log_b = np.log(close[TICKER_B])
    #@slot hedge_ratio
    spread = log_a - beta * log_b
    #@slot lookahead
    state = pd.Series(np.nan, index=close.index)
    state[zscore > entry_z] = -1.0
    state[zscore < -entry_z] = 1.0
    state[zscore.abs() < ${EXIT_Z}] = 0.0
    state = state.ffill().fillna(0.0)
    weights = pd.DataFrame({TICKER_A: state, TICKER_B: -beta * state}).div(1 + abs(beta), axis=0)
    return weights.fillna(0.0)
"""
PAIRS_GRID = {"Z_WINDOW": (20, 40, 60), "ENTRY_Z": (1.5, 2.0, 2.5)}


def _hedge_ratio_slot(params, knobs):
    if knobs["fit_window"] == "full":
        return "beta = np.polyfit(log_b, log_a, 1)[0]"
    m = params["MIN_OBS"]
    return f"beta = log_a.expanding({m}).cov(log_b) / log_b.expanding({m}).var()"


def _pairs_zscore_slot(params, knobs):
    r = _roll(params, knobs, "z_window")
    return f"zscore = (spread - spread.{r}.mean()) / spread.{r}.std()"


def _pairs_params(rng, data_start, data_end):
    a, b = PAIRS[int(rng.integers(len(PAIRS)))]
    if rng.random() < 0.5:
        a, b = b, a
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "TICKER_A": a,
        "TICKER_B": b,
        "START": start,
        "END": end,
        "MIN_OBS": int(rng.choice([126, 252])),
        "Z_WINDOW": int(rng.choice([20, 40, 60])),
        "ENTRY_Z": float(rng.choice([1.5, 2.0, 2.5])),
        "EXIT_Z": float(rng.choice([0.25, 0.5])),
        **style_params(rng, CENTER, (start, end)),
    }


PAIRS_ZSCORE = Template(
    name="pairs_zscore",
    family="stat_arb",
    source=partial(
        strategy_source,
        header=PAIRS_HEADER,
        load=load_multi("[TICKER_A, TICKER_B]", dropna=True),
        constants="Z_WINDOW, ENTRY_Z = ${Z_WINDOW}, ${ENTRY_Z}",
        grid=grid_line(("Z_WINDOW", "ENTRY_Z"), PAIRS_GRID),
        function=PAIRS_FUNCTION,
        call="weights = make_weights(close, Z_WINDOW, ENTRY_Z)",
        names="Z_WINDOW, ENTRY_Z",
        multi=True,
    ),
    slots=_slots(True, hedge_ratio=_hedge_ratio_slot, lookahead=_pairs_zscore_slot),
    sample_params=_pairs_params,
    family_knobs=_family_knobs,
    tickers=lambda p, k: [p["TICKER_A"], p["TICKER_B"]],
    bug_types=BUGS,
)

# ---------------------------------------------------------------- volatility targeting

SINGLE_HEADER = (
    IMPORTS
    + """
TICKER = "${TICKER}"
START, END = "${START}", "${END}"
"""
)

VOL_FUNCTION = """
def make_weights(close, vol_window, regime_z):
    daily_ret = close / close.shift(1) - 1
    #@slot lookahead
    #@slot regime
    exposure = (${TARGET_VOL} / vol).clip(upper=${MAX_LEVERAGE})
    exposure[vol_z > regime_z] = ${REGIME_EXPOSURE}
    return exposure.fillna(0.0)
"""
VOL_GRID = {"VOL_WINDOW": (10, 20, 60, 120), "REGIME_Z": (0.5, 1.0, 2.0, 3.0)}


def _vol_slot(params, knobs):
    return f"vol = daily_ret.{_roll(params, knobs, 'vol_window')}.std() * np.sqrt(252)"


def _regime_slot(params, knobs):
    if knobs["fit_window"] == "full":
        return "vol_z = (vol - vol.mean()) / vol.std()"
    m = params["MIN_OBS"]
    return f"vol_z = (vol - vol.expanding({m}).mean()) / vol.expanding({m}).std()"


def _vol_params(rng, data_start, data_end):
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "TICKER": str(rng.choice(SINGLE_ASSET)),
        "START": start,
        "END": end,
        "VOL_WINDOW": int(rng.choice([20, 40, 60])),
        "TARGET_VOL": float(rng.choice([0.10, 0.15])),
        "MAX_LEVERAGE": float(rng.choice([1.0, 1.5, 2.0])),
        "MIN_OBS": int(rng.choice([252, 504])),
        "REGIME_Z": float(rng.choice([1.0, 1.5, 2.0])),
        "REGIME_EXPOSURE": float(rng.choice([0.0, 0.25])),
        **style_params(rng, CENTER, (start, end)),
    }


VOL_TARGET = Template(
    name="vol_target",
    family="stat_arb",
    source=partial(
        strategy_source,
        header=SINGLE_HEADER,
        load=load_single(),
        constants="VOL_WINDOW, REGIME_Z = ${VOL_WINDOW}, ${REGIME_Z}",
        grid=grid_line(("VOL_WINDOW", "REGIME_Z"), VOL_GRID),
        function=VOL_FUNCTION,
        call="weights = make_weights(close, VOL_WINDOW, REGIME_Z)",
        names="VOL_WINDOW, REGIME_Z",
        multi=False,
    ),
    slots=_slots(False, lookahead=_vol_slot, regime=_regime_slot),
    sample_params=_vol_params,
    family_knobs=_family_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
)

# ---------------------------------------------------------------- z-score reversion


def _zscore_function(params):
    if params["LONG_SHORT"]:
        rules = (
            "    state[zscore < -entry_z] = 1.0\n"
            "    state[zscore > entry_z] = -1.0\n"
            "    state[zscore.abs() < ${EXIT_Z}] = 0.0\n"
        )
    else:
        rules = "    state[zscore < -entry_z] = 1.0\n    state[zscore > -${EXIT_Z}] = 0.0\n"
    return (
        "def make_weights(close, window, entry_z):\n"
        "    #@slot lookahead\n"
        "    #@slot scale\n"
        "    zscore = deviation / scale\n"
        "    state = pd.Series(np.nan, index=close.index)\n"
        + rules
        + "    return state.ffill().fillna(0.0)\n"
    )


def _deviation_slot(params, knobs):
    return f"deviation = close / close.{_roll(params, knobs, 'window')}.mean() - 1"


def _scale_slot(params, knobs):
    if knobs["fit_window"] == "full":
        return "scale = deviation.std()"
    return f"scale = deviation.expanding({params['MIN_OBS']}).std()"


ZSCORE_GRID = {"WINDOW": (5, 10, 20), "ENTRY_Z": (1.0, 1.5, 2.0)}


def _zscore_params(rng, data_start, data_end):
    start, end = random_period(rng, 6, data_start, data_end)
    return {
        "TICKER": str(rng.choice(SINGLE_ASSET)),
        "START": start,
        "END": end,
        "WINDOW": int(rng.choice([5, 10, 20])),
        "ENTRY_Z": float(rng.choice([1.0, 1.5, 2.0])),
        "EXIT_Z": float(rng.choice([0.0, 0.25, 0.5])),
        "MIN_OBS": int(rng.choice([252, 504])),
        "LONG_SHORT": bool(rng.random() < 0.5),
        **style_params(rng, CENTER, (start, end)),
    }


def _zscore_source(params):
    return strategy_source(
        params,
        header=SINGLE_HEADER,
        load=load_single(),
        constants="WINDOW, ENTRY_Z = ${WINDOW}, ${ENTRY_Z}",
        grid=grid_line(("WINDOW", "ENTRY_Z"), ZSCORE_GRID),
        function=_zscore_function(params),
        call="weights = make_weights(close, WINDOW, ENTRY_Z)",
        names="WINDOW, ENTRY_Z",
        multi=False,
    )


ZSCORE_REVERSION = Template(
    name="zscore_reversion",
    family="stat_arb",
    source=_zscore_source,
    slots=_slots(False, lookahead=_deviation_slot, scale=_scale_slot),
    sample_params=_zscore_params,
    family_knobs=_family_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
)
