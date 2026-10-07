"""Diagnostics (section 6.1, contract v3): each one is the fix of the flaw it targets, on the
strategy's reported period, with known answers checked against direct runs."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from auditor import diagnostics as dg
from auditor.data import synthetic_prices
from auditor.inject import effects as fx
from auditor.metrics import break_even_bps
from auditor.templates import TEMPLATES, TemplateInstance
from auditor.universe import ALL_TICKERS, reference_universe


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=1)


def _inst(name, seed=0, **knobs):
    base = TEMPLATES[name].sample(seed)
    return TemplateInstance(base.template, base.params, {**base.default_knobs, **knobs})


def _searched(name, **knobs):
    seed = next(s for s in range(200) if TEMPLATES[name].sample(s).params["OPTIMIZE"])
    return _inst(name, seed, **knobs)


def _reported_sharpe(result):
    return fx.annual_sharpe(fx.reported_returns(result))


def test_fill_lag_on_a_same_close_fill_is_the_next_close_fix(prices):
    s = _inst("momentum", fill="same_close")
    r = dg.fill_lag_test(s, prices)
    fixed = s.run(prices, fill="next_close")
    assert r["after"] == pytest.approx(_reported_sharpe(fixed), abs=1e-12)
    assert r["before"] == pytest.approx(_reported_sharpe(s.run(prices)), abs=1e-12)
    assert r["details"]["delta_sharpe"] == pytest.approx(r["before"] - r["after"])


def test_shift_test_delays_the_signal(prices):
    s = _inst("ma_crossover")
    r = dg.shift_test(s, prices, shift=2, metric="total_return")
    lagged = s.run(prices, signal_lag=2)
    assert r["metric"] == "total_return"
    assert r["after"] == pytest.approx((1 + fx.reported_returns(lagged)).prod() - 1)
    assert r["details"]["change"] == {"signal_lag": 2}


def test_cost_test_known_answers(prices):
    s = _inst("reversal", cost_model="none")
    r = dg.cost_test(s, prices)
    free = fx.restrict(s.run(prices, cost_model="none"))
    d = r["details"]
    assert d["break_even_bps"] == pytest.approx(break_even_bps(free))
    assert d["sweep_sharpe"]["0"] == pytest.approx(fx.annual_sharpe(free.net_returns))
    # charging exactly the break-even cost leaves a zero mean, hence zero Sharpe
    sweep = dg.cost_test(s, prices, sweep_bps=(d["break_even_bps"],))["details"]["sweep_sharpe"]
    assert abs(next(iter(sweep.values()))) < 1e-9
    assert r["cost_model"] == dg.REALISTIC_COST_MODEL and math.isfinite(r["after"])
    low, high = d["cost_range_bps"]
    assert low <= high and d["severity"] in ("high", "medium", "low")


@pytest.mark.parametrize(
    "fn, name",
    [(dg.purge_test, "ma_crossover"), (dg.time_split_test, "momentum"),
     (dg.expanding_refit_test, "rsi_reversion"), (dg.universe_test, "vol_target"),
     (dg.oos_test, "ml_logistic")],
)  # fmt: skip
def test_diagnostics_refuse_strategies_without_their_knob(prices, fn, name):
    with pytest.raises(TypeError, match="needs the"):
        fn(_inst(name), prices)


def test_applicable_diagnostics_follow_the_knobs():
    common = {"shift_test", "fill_lag_test", "cost_test", "truncation_test"}
    assert set(dg.applicable(_inst("ma_crossover"))) == common | {"oos_test"}
    assert set(dg.applicable(_inst("momentum"))) == common | {"oos_test", "universe_test"}
    assert set(dg.applicable(_inst("pairs_zscore"))) == common | {
        "oos_test",
        "expanding_refit_test",
    }
    assert set(dg.applicable(_inst("ml_logistic"))) == common | {
        "purge_test", "time_split_test", "expanding_refit_test"}  # fmt: skip
    assert set(dg.applicable(_inst("ml_walk_forward"))) == common | {
        "purge_test", "expanding_refit_test"}  # fmt: skip


def test_oos_test_expected_inflation(prices):
    clean = _searched("ma_crossover")
    r = dg.oos_test(clean, prices)
    # the search fields are there for clean code too (no leak); its report is already honest
    assert r["details"]["expected_inflation"] > 0 and r["before"] == r["after"]
    flawed = _searched("ma_crossover", oos_start=None)
    r = dg.oos_test(flawed, prices)
    ns = flawed.signal(prices)[1]
    sel = fx.expected_max_sharpe(list(ns["scores"].values()))
    assert r["details"]["expected_inflation"] == pytest.approx(sel["expected_inflation"])
    assert r["details"]["n_trials"] == len(ns["GRID"])
    assert r["details"]["selection_adjusted_sharpe"] == pytest.approx(
        r["before"] - sel["expected_inflation"]
    )
    honest = clean.run(prices)
    assert r["after"] == pytest.approx(_reported_sharpe(honest), abs=1e-12)
    assert r["details"]["report_start"] == flawed.params["START"]


def test_expected_max_sharpe_known_answer():
    # sd 1 across 2 trials: (1 - g) * Z(1/2) + g * Z(1 - 1/(2e)) = g * Z(0.816)
    vals = [0.0, math.sqrt(2)]  # sample sd = 1
    from statistics import NormalDist

    expected = fx.EULER_GAMMA * NormalDist().inv_cdf(1 - 1 / (2 * math.e))
    assert fx.expected_max_sharpe(vals)["expected_inflation"] == pytest.approx(expected)
    assert fx.expected_max_sharpe([1.0, float("nan")])["n_trials"] == 1


def test_universe_test_default_is_the_hindsight_control(prices):
    s = _inst("momentum", universe=["AAPL", "MSFT", "NVDA", "AMD", "NFLX", "AMZN"])
    r = dg.universe_test(s, prices)
    assert r["details"]["universe_after"] == reference_universe(s.default_knobs["universe"])
    assert set(r["details"]["universe_after"]).isdisjoint(s.default_knobs["universe"])


def test_truncation_test_clean_vs_lookahead(prices):
    for name in ("ma_crossover", "zscore_reversion", "ml_logistic"):
        assert dg.truncation_test(_inst(name), prices)["after"] == 0
        r = dg.truncation_test(_inst(name, lookahead=True), prices)
        assert r["after"] > 0 and r["details"]["n_changed"] >= 1


def test_truncation_test_counts_code_that_cannot_run_on_past_data(prices):
    late = synthetic_prices(("AAA", "BBB", "CCC", "DDD"), n_days=2000, start="2008-01-02", seed=3)
    late = late[~((late.index.get_level_values("ticker") == "DDD")
                  & (late.index.get_level_values("date") < "2014-06-01"))]  # fmt: skip
    s = _inst("momentum", universe=["AAA", "BBB", "CCC", "DDD"])
    s.params.update(START="2010-01-01", END="2015-12-31")
    r = dg.truncation_test(s, late)
    assert r["details"]["n_crashed"] >= 1 and r["after"] > 0
    assert "KeyError" in r["details"]["errors"][0]


def test_run_all_is_json_ready_and_severity_follows_the_rules(prices):
    s = _inst("ml_logistic", split="shuffled", cost_model="none")
    out = dg.run_all(s, prices)
    json.dumps(out, allow_nan=False, default=str)  # z clipped, no inf
    for name, r in out.items():
        assert -dg.Z_CLIP <= r["details"].get("z", 0) <= dg.Z_CLIP
        if name != "truncation_test":
            assert dg.severity(r) in ("high", "medium", "low")
    assert out["time_split_test"]["metric"] == "accuracy_same_days"
    assert dg.severity({"diagnostic": "oos_test", "before": -0.2, "after": 0.1,
                        "details": {"expected_inflation": 0.9}}) == "low"  # fmt: skip
    with pytest.raises(ValueError, match="detects"):
        dg.severity(out["truncation_test"])


def test_diagnostics_reuse_the_as_written_run(prices):
    s = _inst("low_vol")
    dg.shift_test(s, prices)
    n = len(s._cache)
    dg.fill_lag_test(s, prices)
    assert len(s._cache) == n  # same before run, same after run (signal_lag + 1)
    np.testing.assert_allclose(
        dg.shift_test(s, prices)["after"], dg.fill_lag_test(s, prices)["after"]
    )
    assert isinstance(dg.REALISTIC_COST_MODEL, str) and pd.Timestamp("2020-01-01")


def test_cost_test_measures_the_cost_the_code_charges(prices):
    free = dg.cost_test(_inst("momentum", cost_model="none"), prices)
    flat = dg.cost_test(_inst("momentum", cost_model="flat-7bps"), prices)
    assert free["details"]["cost_charged_bps"] == pytest.approx(0, abs=1e-9)
    assert flat["details"]["cost_charged_bps"] == pytest.approx(7, rel=0.02)
    for r in (free, flat):  # the evidence never names the as-written cost model
        assert "none" not in json.dumps(r) and "flat-" not in json.dumps(r)


def test_results_are_json_safe_for_a_strategy_that_never_trades(prices):
    s = _inst("rsi_reversion")
    s.params.update(ENTRY=-1)  # RSI never drops below -1: no trade, ever
    out = dg.run_all(s, prices)
    text = json.dumps(out, allow_nan=False)
    assert out["cost_test"]["details"]["break_even_bps"] is None and "NaN" not in text
    assert dg.severity(out["cost_test"]) == "low"
