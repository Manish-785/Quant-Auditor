"""Single-asset technical templates: MA crossover and RSI mean reversion."""

from __future__ import annotations

from auditor.templates.base import Template, random_period
from auditor.templates.blocks import IMPORTS, compose, load_single, shared_slots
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


# ---------------------------------------------------------------- MA crossover

MA_SIGNAL = """
fast_ma = close.rolling(${FAST}).mean()
slow_ma = close.rolling(${SLOW}).mean()
signal = np.where(fast_ma > slow_ma, 1.0, ${SHORT_WEIGHT})
weights = pd.Series(signal, index=close.index).where(slow_ma.notna(), 0.0)
"""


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
    }


MA_CROSSOVER = Template(
    name="ma_crossover",
    family="single_asset",
    source=compose(HEADER + load_single(), MA_SIGNAL),
    slots=shared_slots(multi=False),
    sample_params=_ma_params,
    family_knobs=lambda p: {},
    tickers=_single_tickers,
    bug_types=BUGS,
)

# ---------------------------------------------------------------- RSI mean reversion

RSI_SIGNAL = """
change = close.diff()
avg_gain = change.clip(lower=0).rolling(${RSI_WINDOW}).mean()
avg_loss = (-change.clip(upper=0)).rolling(${RSI_WINDOW}).mean()
rsi = 100 - 100 / (1 + avg_gain / avg_loss)
state = pd.Series(np.nan, index=close.index)
state[rsi < ${ENTRY}] = 1.0
state[rsi > ${EXIT}] = 0.0
weights = state.ffill().fillna(0.0)
"""


# Oversold thresholds scale with the window: short RSIs swing to extremes, RSI(14) rarely
# drops below 25 on a broad ETF (RSI(14) < 10 never triggered on SPY-like data).
RSI_ENTRY = {2: (5, 10, 15), 5: (15, 20, 25), 7: (20, 25, 30), 14: (25, 30, 35)}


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
    }


RSI_REVERSION = Template(
    name="rsi_reversion",
    family="single_asset",
    source=compose(HEADER + load_single(), RSI_SIGNAL),
    slots=shared_slots(multi=False),
    sample_params=_rsi_params,
    family_knobs=lambda p: {},
    tickers=_single_tickers,
    bug_types=BUGS,
)
