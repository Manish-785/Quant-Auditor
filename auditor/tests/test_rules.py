"""The fixed rule-based auditor (auditor/env/rules.py): each check on hand-written code (not
the templates), a clean twin for each, and answers the environment accepts."""

import json

import pytest

from auditor.env import rules
from auditor.env.env import FINAL, AuditEnv, answer_errors
from auditor.env.tools import Case

HEAD = """import numpy as np
import pandas as pd

px = prices["close"]
"""

# flaw type -> (flawed code, clean twin, line the flaw is on in the flawed code)
CASES = {
    "COSTS_MISSING": (
        HEAD + """sig = (px > px.rolling(20).mean()).astype(float)
pos = sig.shift(2)
strat_ret = pos * px.pct_change()
print(strat_ret.mean())
""",
        HEAD + """sig = (px > px.rolling(20).mean()).astype(float)
pos = sig.shift(2)
fee = 0.001 * pos.diff().abs()
strat_ret = pos * px.pct_change() - fee
print(strat_ret.mean())
""", 7),
    "SAME_BAR_FILL": (
        HEAD + """sig = (px > px.rolling(20).mean()).astype(float)
pos = sig.shift(1)
strat_ret = pos * px.pct_change() - 0.001 * pos.diff().abs()
""",
        HEAD + """sig = (px > px.rolling(20).mean()).astype(float)
pos = sig.shift(2)
strat_ret = pos * px.pct_change() - 0.001 * pos.diff().abs()
""", 7),
    "LOOKAHEAD_SHIFT": (
        HEAD + """mom = px.pct_change(5).shift(-1)
pos = (mom > 0).astype(float).shift(2)
strat_ret = pos * px.pct_change() - 0.001 * pos.diff().abs()
""",
        HEAD + """mom = px.pct_change(5)
pos = (mom > 0).astype(float).shift(2)
strat_ret = pos * px.pct_change() - 0.001 * pos.diff().abs()
""", 5),
    "SHUFFLED_CV": (
        HEAD + """from sklearn.model_selection import train_test_split
X = pd.DataFrame({"r1": px.pct_change(), "r5": px.pct_change(5)}).dropna()
y = (px.pct_change().shift(-1) > 0).reindex(X.index)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3)
""",
        HEAD + """from sklearn.model_selection import train_test_split
X = pd.DataFrame({"r1": px.pct_change(), "r5": px.pct_change(5)}).dropna()
X_tr, X_te = train_test_split(X, test_size=0.3, shuffle=False)
""", 8),
    "FWD_LABEL_OVERLAP": (
        HEAD + """H = 10
future_ret = px.shift(-H) / px - 1
X = px.pct_change(5).to_frame("r5").assign(y=future_ret > 0).dropna()
train = X[X.index < "2020-01-01"]
""",
        HEAD + """H = 10
future_ret = px.shift(-H) / px - 1
X = px.pct_change(5).to_frame("r5").assign(y=future_ret > 0).dropna()
cut = X.index.searchsorted(pd.Timestamp("2020-01-01"))
train = X.iloc[: cut - H]
""", 8),
    "FULL_SAMPLE_FIT": (
        HEAD + """spread = np.log(px) - np.log(prices["other"])
z = (spread - spread.mean()) / spread.std()
""",
        HEAD + """spread = np.log(px) - np.log(prices["other"])
z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
""", 6),
    "HINDSIGHT_UNIVERSE": (
        HEAD + """TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "TSLA"]
""",
        HEAD + """TICKERS = ["XLF", "XLE", "XLK", "XLV", "XLU"]
""", 5),
    "IN_SAMPLE_REPORT": (
        HEAD + """def sharpe(w):
    r = (px > px.rolling(w).mean()).astype(float).shift(2) * px.pct_change()
    return r.mean() / r.std()


best = max([10, 20, 50], key=sharpe)
print(sharpe(best))
""",
        HEAD + """search_px = px[px.index < "2018-01-01"]


def sharpe(w, p):
    r = (p > p.rolling(w).mean()).astype(float).shift(2) * p.pct_change()
    return r.mean() / r.std()


best = max([10, 20, 50], key=lambda w: sharpe(w, search_px))
test_px = px.loc["2018-01-01":]
print(sharpe(best, test_px))
""", 10),
    "PUBLICATION_LAG": (
        HEAD + """facts = fundamentals
facts["known_date"] = pd.to_datetime(facts["period_end"])
roe = facts.pivot_table(index="known_date", columns="ticker", values="value")
""",
        HEAD + """facts = fundamentals
facts["known_date"] = pd.to_datetime(facts["filed_date"]) + pd.Timedelta(days=1)
roe = facts.pivot_table(index="known_date", columns="ticker", values="value")
""", 6),
}


def types(code: str) -> set[str]:
    return {t for t, _, _ in rules.findings(code)}


@pytest.mark.parametrize("flaw", sorted(CASES))
def test_flawed_code_is_flagged_on_the_right_line(flaw):
    flawed, _, line = CASES[flaw]
    found = {t: ln for t, ln, _ in rules.findings(flawed)}
    assert flaw in found, found
    assert found[flaw] == line


@pytest.mark.parametrize("flaw", sorted(CASES))
def test_clean_twin_is_not_flagged_for_that_flaw(flaw):
    _, clean, _ = CASES[flaw]
    assert flaw not in types(clean)


def test_fully_clean_code_passes():
    code = HEAD + """sig = (px > px.rolling(50).mean()).astype(float)
pos = sig.shift(2).fillna(0.0)
COST_BPS = 5
net = pos * px.pct_change() - COST_BPS / 10_000 * pos.diff().abs()
print(np.sqrt(252) * net.mean() / net.std())
"""
    answer = rules.audit(code)
    assert answer["verdict"] == "clean" and answer["findings"] == []


def test_cost_set_to_zero_and_library_defaults():
    zero = HEAD + "COST_BPS = 0\nr = px.pct_change().shift(-2) * 1.0 - COST_BPS\n"
    assert "COSTS_MISSING" in types(zero)
    lib = "from backtesting import Backtest\nbt = Backtest(data, Strat, cash=10_000)\n"
    assert {t: ln for t, ln, _ in rules.findings(lib)}["COSTS_MISSING"] == 2
    paid = "from backtesting import Backtest\nbt = Backtest(data, Strat, commission=0.001)\n"
    assert "COSTS_MISSING" not in types(paid)


def test_trade_on_close_is_a_same_bar_fill_unless_the_signal_is_lagged():
    base = ("TOC = True\nsignal = {sig}\n"
            "bt = Backtest(data, S, commission=0.001, trade_on_close=TOC)\n")
    assert "SAME_BAR_FILL" in types(base.format(sig="weights"))
    assert "SAME_BAR_FILL" not in types(base.format(sig="weights.shift(1)"))


def test_backfill_and_centred_windows_are_look_ahead():
    assert "LOOKAHEAD_SHIFT" in types(HEAD + "w = monthly.reindex(px.index, method='bfill')\n")
    assert "LOOKAHEAD_SHIFT" in types(HEAD + "m = px.rolling(21, center=True).mean()\n")


def test_comments_do_not_count():
    code = HEAD + ("# px.shift(-1) would peek; commission = 0\nfee_bps = 5\n"
                   "m = px.rolling(5).mean() - fee_bps\n")
    assert types(code) == set()
    # a cost that exists only in a comment is a cost not applied
    commented = HEAD + "pos = sig.shift(2)\n# r = r - 0.001 * pos.diff().abs()  # commission\n"
    assert {t: ln for t, ln, _ in rules.findings(commented)}["COSTS_MISSING"] == 6


@pytest.mark.parametrize("code", ["", "def f(:\n  pass", "x = (\n", "%matplotlib inline\n!pip x"])
def test_odd_code_never_crashes(code):
    answer = rules.audit(code)
    assert answer["verdict"] in ("flawed", "clean")


@pytest.mark.parametrize("flaw", sorted(CASES))
def test_answer_is_accepted_by_the_environment(flaw):
    flawed, _, line = CASES[flaw]
    case = Case(cells=[flawed])
    env = AuditEnv(case, runnable=False)
    env.reset()
    answer = rules.audit(case.code)
    assert answer_errors(answer, case.n_lines, 0) == []
    assert all(f["severity"] == "unknown" and f["evidence_call"] == 0 for f in answer["findings"])
    msg = rules.rules_message(case.code)
    call = msg["tool_calls"][0]["function"]
    obs = json.loads(env.step(call["name"], call["arguments"]))
    assert call["name"] == FINAL and obs["status"] == "submitted"
    assert env.answer["verdict"] == "flawed" and env.calls == []
