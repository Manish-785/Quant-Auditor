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
is still missing would itself depend on the future). The report covers the test period
(``SPLIT_DATE`` on); so does every metric that judges the strategy.

``ml_walk_forward`` retrains every ``RETRAIN_EVERY`` days on earlier data (all of it, or the
last ``TRAIN_WINDOW`` rows), purging the last ``embargo_days`` rows before each retrain
(labels that reach into the period being predicted). With many retrains the missing purge
(FWD_LABEL_OVERLAP) leaks at every boundary instead of once; measured on real prices it only
moves results when the training window is short (126 rows: Sharpe +0.17 on average, about
zero with an expanding window), because a few leaked rows barely change a model fitted on
thousands.
"""

from __future__ import annotations

import pandas as pd

from auditor.templates.base import Template, style_params
from auditor.templates.blocks import compose, load_single, lookahead_form, shared_slots
from auditor.universe import SINGLE_ASSET

BUGS = (
    "FWD_LABEL_OVERLAP", "SHUFFLED_CV", "FULL_SAMPLE_FIT", "LOOKAHEAD_SHIFT", "COSTS_MISSING",
    "SAME_BAR_FILL",
)  # fmt: skip
WALK_FORWARD_BUGS = tuple(b for b in BUGS if b != "SHUFFLED_CV")
ML_KNOBS = {"split": "time", "fit_window": "expanding"}
ML_LOOKAHEAD = ("neg_shift", "center")

REPORT = """# %% report
test_returns = net_returns.loc[${REPORT_FROM}:]
sharpe = np.sqrt(252) * test_returns.mean() / test_returns.std()
total_return = (1 + test_returns).prod() - 1
print(f"Sharpe: {sharpe:.2f}  Total return: {total_return:.1%}  Accuracy: {accuracy:.1%}")
"""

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


def _feature_slot(other: str, vol_window: int):
    """The return and volatility features; look-ahead forms: tomorrow's return as "ret_1d",
    or a centred volatility window."""

    def slot(params, knobs):
        form = lookahead_form(params, knobs, ML_LOOKAHEAD)
        ret_1d = "daily_ret.shift(-1)" if form == "neg_shift" else "daily_ret"
        center = ", center=True" if form == "center" else ""
        roll = f"rolling({vol_window}{center})"
        return f'"ret_1d": {ret_1d},\n{other}"vol_{vol_window}d": daily_ret.{roll}.std(),'

    return slot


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
        "REPORT_FROM": "SPLIT_DATE",
        **style_params(rng, ML_LOOKAHEAD),
    }


def _ml_knobs(params):
    return {**ML_KNOBS, "embargo_days": int(params["HORIZON"])}


# ---------------------------------------------------------------- logistic regression

LOGIT_SIGNAL = (
    TREND
    + """daily_ret = close / close.shift(1) - 1
features = pd.DataFrame({
    #@slot lookahead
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


LOGIT_FEATURES = _feature_slot(
    '"ret_5d": close / close.shift(5) - 1,\n"ret_20d": close / close.shift(20) - 1,\n', 20
)
RF_FEATURES = _feature_slot(
    '"ret_10d": close / close.shift(10) - 1,\n"ret_60d": close / close.shift(60) - 1,\n', 10
)


def _split_date(params, knobs):
    return params["SPLIT_DATE"]


ML_LOGISTIC = Template(
    name="ml_logistic",
    family="ml",
    source=compose(HEADER + load_single(), LOGIT_SIGNAL, REPORT),
    slots={
        **shared_slots(multi=False),
        "split": _split_slot,
        "trend": _trend_slot,
        "lookahead": LOGIT_FEATURES,
    },
    sample_params=_logit_params,
    family_knobs=_ml_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
    report_start=_split_date,
)

# ---------------------------------------------------------------- random forest

RF_SIGNAL = (
    TREND
    + """daily_ret = close / close.shift(1) - 1
volume_mean = volume.expanding(${VOLUME_MIN_OBS}).mean()
volume_z = (volume - volume_mean) / volume.expanding(${VOLUME_MIN_OBS}).std()
features = pd.DataFrame({
    #@slot lookahead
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
        REPORT,
    ),
    slots={
        **shared_slots(multi=False),
        "split": _split_slot,
        "trend": _trend_slot,
        "lookahead": RF_FEATURES,
    },
    sample_params=_rf_params,
    family_knobs=_ml_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=BUGS,
    report_start=_split_date,
)

# ---------------------------------------------------------------- walk-forward retraining

WF_HEADER = """import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

TICKER = "${TICKER}"
START, END = "${START}", "${END}"
FIRST_TEST = "${FIRST_TEST}"
HORIZON = ${HORIZON}
RETRAIN_EVERY = ${RETRAIN_EVERY}
"""

WF_SIGNAL = (
    TREND
    + """daily_ret = close / close.shift(1) - 1
features = pd.DataFrame({
    #@slot lookahead
    "dist_ma50": close / close.rolling(50).mean() - 1,
    "trend_gap": trend_gap,
})
FEATURES = list(features.columns)
forward_ret = close.shift(-HORIZON) / close - 1
label = (forward_ret > 0).astype(float).where(forward_ret.notna())
data = features.assign(label=label).dropna()

test_dates = close.loc[FIRST_TEST:].index
predictions = []
for i in range(0, len(test_dates), RETRAIN_EVERY):
    block = test_dates[i : i + RETRAIN_EVERY]
    #@slot split
    scaler = StandardScaler().fit(train[FEATURES])
    model = LogisticRegression(C=${C}, class_weight="balanced")
    model.fit(scaler.transform(train[FEATURES]), train["label"])
    block_X = features.loc[block].dropna()
    if len(block_X):
        block_pred = model.predict(scaler.transform(block_X))
        predictions.append(pd.Series(block_pred, index=block_X.index))
prediction = pd.concat(predictions)
scored = label.reindex(prediction.index).dropna()
accuracy = (prediction[scored.index] == scored).mean()
weights = ${POSITION}.reindex(close.index).fillna(0.0)
"""
)


def _wf_source(params):
    header, signal = WF_HEADER, WF_SIGNAL
    if params["TRAIN_WINDOW"]:
        header += "TRAIN_WINDOW = ${TRAIN_WINDOW}\n"
        signal = signal.replace(
            "    #@slot split\n", "    #@slot split\n    train = train.iloc[-TRAIN_WINDOW:]\n"
        )
    return compose(header + load_single(), signal, REPORT)


def _wf_split_slot(params, knobs):
    embargo = int(knobs["embargo_days"])
    if embargo == 0:
        return "train = data[data.index < block[0]]"
    return (
        "block_pos = close.index.searchsorted(block[0])\n"
        f"train = data[data.index < close.index[block_pos - {embargo}]]"
    )


def _wf_params(rng, data_start, data_end):
    y0, y1 = pd.Timestamp(data_start).year + 1, pd.Timestamp(data_end).year - 1
    start_year = int(rng.integers(y0, y1 - 8 + 2))  # >= 4 first-train years + >= 4 test years
    first_test = int(rng.integers(start_year + 4, y1 - 3 + 1))
    end_year = int(rng.integers(first_test + 3, y1 + 1))
    return {
        "TICKER": str(rng.choice(SINGLE_ASSET)),
        "START": f"{start_year}-01-01",
        "END": f"{end_year}-12-31",
        "FIRST_TEST": f"{first_test}-01-01",
        "HORIZON": int(rng.choice([5, 10, 20])),
        "RETRAIN_EVERY": int(rng.choice([21, 63, 126])),
        "TRAIN_WINDOW": [None, 126, 252][int(rng.integers(3))],
        "C": float(rng.choice([0.1, 1.0, 10.0])),
        "POSITION": str(rng.choice(["prediction", "(2 * prediction - 1)"])),
        "TREND_MIN_OBS": int(rng.choice([252, 504])),
        "REPORT_FROM": "FIRST_TEST",
        **style_params(rng, ML_LOOKAHEAD),
    }


def _wf_knobs(params):
    return {"fit_window": "expanding", "embargo_days": int(params["HORIZON"])}


ML_WALK_FORWARD = Template(
    name="ml_walk_forward",
    family="ml",
    source=_wf_source,
    slots={
        **shared_slots(multi=False),
        "split": _wf_split_slot,
        "trend": _trend_slot,
        "lookahead": LOGIT_FEATURES,
    },
    sample_params=_wf_params,
    family_knobs=_wf_knobs,
    tickers=lambda p, k: [p["TICKER"]],
    bug_types=WALK_FORWARD_BUGS,
    report_start=lambda p, k: p["FIRST_TEST"],
)
