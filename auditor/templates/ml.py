"""ML templates: a classifier predicts the sign of the forward ``HORIZON``-day return from
lagged features; the strategy is long (or long/short) on the predicted direction during the
test period only.

Clean methodology (the knobs' defaults):

* ``split="time"``: train before ``SPLIT_DATE``, predict after it (``"shuffled"`` uses a random
  ``train_test_split``: the SHUFFLED_CV flaw);
* ``embargo_days=HORIZON``: training rows whose forward labels reach past ``SPLIT_DATE`` are
  purged (0 = the FWD_LABEL_OVERLAP flaw);
* ``fit_window="expanding"``: the price-trend feature (log price minus a fitted linear trend)
  uses a trend fitted only on data up to each day (``"full"`` fits it on the whole sample: the
  FULL_SAMPLE_FIT flaw, which tells the model where price ends up relative to its trend).

A full-sample StandardScaler is deliberately *not* used as the FULL_SAMPLE_FIT example: it is
an affine rescaling, so a re-fitted logistic regression (and any tree model) makes the same
predictions with or without it. A flaw with no effect would teach the auditor noise.

Predictions use only features known at each close, and every test day with complete
features is traded whether or not its label is known yet (dropping test days whose label
is still missing would itself depend on the future).
"""

from __future__ import annotations

import pandas as pd

from auditor.templates.base import Template
from auditor.templates.blocks import compose, load_single, shared_slots
from auditor.universe import SINGLE_ASSET

BUGS = ("FWD_LABEL_OVERLAP", "SHUFFLED_CV", "FULL_SAMPLE_FIT", "LOOKAHEAD_SHIFT")
ML_KNOBS = {"split": "time", "fit_window": "expanding"}

TREND = """t = pd.Series(np.arange(len(close)), index=close.index, dtype=float)
log_close = np.log(close)
#@slot trend
trend_gap = log_close - (trend_level + trend_slope * t)
"""

HEADER = """import numpy as np
import pandas as pd
${MODEL_IMPORT}
from sklearn.model_selection import train_test_split

TICKER = "${TICKER}"
START, END = "${START}", "${END}"
SPLIT_DATE = "${SPLIT_DATE}"
HORIZON = ${HORIZON}
"""

LABELS = """FEATURES = list(features.columns)
forward_ret = close.shift(-HORIZON) / close - 1
label = (forward_ret > 0).astype(float).where(forward_ret.notna())
data = features.assign(label=label).dropna()
#@slot split
"""

PREDICT_AND_TRADE = """prediction = pd.Series(model.predict(${TEST_INPUT}), index=test_X.index)
scored = label.reindex(test_X.index).dropna()
accuracy = (prediction[scored.index] == scored).mean()
weights = ${POSITION}.reindex(close.index).fillna(0.0)
"""


def _split_slot(params, knobs):
    if knobs["split"] == "shuffled":
        return (
            f"train, test = train_test_split(data, test_size={params['TEST_SIZE']}, "
            "shuffle=True, random_state=0)\n"
            "test_X = test[FEATURES].sort_index()"
        )
    embargo = int(knobs["embargo_days"])
    if embargo == 0:
        train = "train = data[data.index < SPLIT_DATE]"
    else:
        train = (
            "split_pos = close.index.searchsorted(pd.Timestamp(SPLIT_DATE))\n"
            f"train = data[data.index < close.index[split_pos - {embargo}]]"
        )
    return train + "\ntest_X = features.loc[SPLIT_DATE:].dropna()"


def _ml_params(rng, data_start, data_end):
    y0, y1 = pd.Timestamp(data_start).year + 1, pd.Timestamp(data_end).year - 1
    start_year = int(rng.integers(y0, y1 - 8 + 2))  # >= 5 train years + >= 3 test years
    split_year = int(rng.integers(start_year + 5, y1 - 2 + 1))
    end_year = int(rng.integers(split_year + 2, y1 + 1))
    return {
        "TICKER": str(rng.choice(SINGLE_ASSET)),
        "START": f"{start_year}-01-01",
        "END": f"{end_year}-12-31",
        "SPLIT_DATE": f"{split_year}-01-01",
        "HORIZON": int(rng.choice([5, 10, 20])),
        "TEST_SIZE": float(rng.choice([0.2, 0.3])),
        "POSITION": str(rng.choice(["prediction", "(2 * prediction - 1)"])),
        "TREND_MIN_OBS": int(rng.choice([252, 504])),
    }


def _ml_knobs(params):
    return {**ML_KNOBS, "embargo_days": int(params["HORIZON"])}


# ---------------------------------------------------------------- logistic regression

LOGIT_SIGNAL = (
    TREND
    + """daily_ret = close / close.shift(1) - 1
features = pd.DataFrame({
    "ret_1d": daily_ret,
    "ret_5d": close / close.shift(5) - 1,
    "ret_20d": close / close.shift(20) - 1,
    "vol_20d": daily_ret.rolling(20).std(),
    "dist_ma50": close / close.rolling(50).mean() - 1,
    "trend_gap": trend_gap,
})
"""
    + LABELS
    + """scaler = StandardScaler().fit(train[FEATURES])
model = LogisticRegression(C=${C}, class_weight="balanced")
model.fit(scaler.transform(train[FEATURES]), train["label"])
"""
    + PREDICT_AND_TRADE
)


def _trend_slot(params, knobs):
    if knobs["fit_window"] == "full":
        return "trend_slope, trend_level = np.polyfit(t, log_close, 1)"
    m = params["TREND_MIN_OBS"]
    return (
        f"trend_slope = t.expanding({m}).cov(log_close) / t.expanding({m}).var()\n"
        f"trend_level = log_close.expanding({m}).mean() - trend_slope * t.expanding({m}).mean()"
    )


def _logit_params(rng, data_start, data_end):
    p = _ml_params(rng, data_start, data_end)
    p.update(
        MODEL_IMPORT=(
            "from sklearn.linear_model import LogisticRegression\n"
            "from sklearn.preprocessing import StandardScaler"
        ),
        C=float(rng.choice([0.1, 1.0, 10.0])),
        TEST_INPUT="scaler.transform(test_X)",
    )
    return p


ML_LOGISTIC = Template(
    name="ml_logistic",
    family="ml",
    source=compose(HEADER + load_single(), LOGIT_SIGNAL),
    slots={**shared_slots(multi=False), "split": _split_slot, "trend": _trend_slot},
    sample_params=_logit_params,
    family_knobs=_ml_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
)

# ---------------------------------------------------------------- random forest

RF_SIGNAL = (
    TREND
    + """daily_ret = close / close.shift(1) - 1
volume_mean = volume.expanding(${VOLUME_MIN_OBS}).mean()
volume_z = (volume - volume_mean) / volume.expanding(${VOLUME_MIN_OBS}).std()
features = pd.DataFrame({
    "ret_1d": daily_ret,
    "ret_10d": close / close.shift(10) - 1,
    "ret_60d": close / close.shift(60) - 1,
    "vol_10d": daily_ret.rolling(10).std(),
    "volume_z": volume_z,
    "trend_gap": trend_gap,
})
"""
    + LABELS
    + """model = RandomForestClassifier(
    n_estimators=${N_TREES}, max_depth=${MAX_DEPTH}, min_samples_leaf=${MIN_LEAF},
    class_weight="balanced", random_state=0, n_jobs=1,
).fit(train[FEATURES], train["label"])
"""
    + PREDICT_AND_TRADE
)


def _rf_params(rng, data_start, data_end):
    p = _ml_params(rng, data_start, data_end)
    p.update(
        MODEL_IMPORT="from sklearn.ensemble import RandomForestClassifier",
        N_TREES=int(rng.choice([50, 100])),
        MAX_DEPTH=int(rng.choice([3, 4, 5])),
        MIN_LEAF=int(rng.choice([20, 50])),
        VOLUME_MIN_OBS=int(rng.choice([60, 120])),
        TEST_INPUT="test_X",
    )
    return p


ML_RANDOM_FOREST = Template(
    name="ml_random_forest",
    family="ml",
    source=compose(
        HEADER + load_single('volume = prices["volume"].unstack()[TICKER].loc[START:END]\n'),
        RF_SIGNAL,
    ),
    slots={**shared_slots(multi=False), "split": _split_slot, "trend": _trend_slot},
    sample_params=_rf_params,
    family_knobs=_ml_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
)
