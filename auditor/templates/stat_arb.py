"""Stat-arb / normalization templates: pairs z-score and volatility targeting.

Both estimate a parameter from data (hedge ratio; volatility-regime mean and std). The clean
version estimates it point-in-time (expanding window); ``fit_window="full"`` uses the whole
sample (the FULL_SAMPLE_FIT flaw).
"""

from __future__ import annotations

from auditor.templates.base import Template, random_period
from auditor.templates.blocks import IMPORTS, compose, load_multi, load_single, shared_slots
from auditor.universe import PAIRS, SINGLE_ASSET

BUGS = (
    "COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT", "IN_SAMPLE_REPORT", "FULL_SAMPLE_FIT",
)  # fmt: skip


def _fit_knob(params):
    return {"fit_window": "expanding"}


# ---------------------------------------------------------------- pairs z-score

PAIRS_HEADER = (
    IMPORTS
    + """
TICKER_A, TICKER_B = "${TICKER_A}", "${TICKER_B}"
START, END = "${START}", "${END}"
"""
)

PAIRS_SIGNAL = """
log_a = np.log(close[TICKER_A])
log_b = np.log(close[TICKER_B])
#@slot hedge_ratio
spread = log_a - beta * log_b
zscore = (spread - spread.rolling(${Z_WINDOW}).mean()) / spread.rolling(${Z_WINDOW}).std()
state = pd.Series(np.nan, index=close.index)
state[zscore > ${ENTRY_Z}] = -1.0
state[zscore < -${ENTRY_Z}] = 1.0
state[zscore.abs() < ${EXIT_Z}] = 0.0
state = state.ffill().fillna(0.0)
weights = pd.DataFrame({TICKER_A: state, TICKER_B: -beta * state}).div(1 + abs(beta), axis=0)
weights = weights.fillna(0.0)
"""


def _hedge_ratio_slot(params, knobs):
    if knobs["fit_window"] == "full":
        return "beta = np.polyfit(log_b, log_a, 1)[0]"
    m = params["MIN_OBS"]
    return f"beta = log_a.expanding({m}).cov(log_b) / log_b.expanding({m}).var()"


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
    }


PAIRS_ZSCORE = Template(
    name="pairs_zscore",
    family="stat_arb",
    source=compose(PAIRS_HEADER + load_multi("[TICKER_A, TICKER_B]", dropna=True), PAIRS_SIGNAL),
    slots={**shared_slots(multi=True), "hedge_ratio": _hedge_ratio_slot},
    sample_params=_pairs_params,
    family_knobs=_fit_knob,
    tickers=lambda p, k: [p["TICKER_A"], p["TICKER_B"]],
    bug_types=BUGS,
)

# ---------------------------------------------------------------- volatility targeting

VOL_HEADER = (
    IMPORTS
    + """
TICKER = "${TICKER}"
START, END = "${START}", "${END}"
"""
)

VOL_SIGNAL = """
daily_ret = close / close.shift(1) - 1
vol = daily_ret.rolling(${VOL_WINDOW}).std() * np.sqrt(252)
#@slot regime
exposure = (${TARGET_VOL} / vol).clip(upper=${MAX_LEVERAGE})
exposure[vol_z > ${REGIME_Z}] = ${REGIME_EXPOSURE}
weights = exposure.fillna(0.0)
"""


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
    }


VOL_TARGET = Template(
    name="vol_target",
    family="stat_arb",
    source=compose(VOL_HEADER + load_single(), VOL_SIGNAL),
    slots={**shared_slots(multi=False), "regime": _regime_slot},
    sample_params=_vol_params,
    family_knobs=_fit_knob,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
)
