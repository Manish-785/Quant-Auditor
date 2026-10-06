"""Strategy templates: rendering, code-vs-engine agreement, no look-ahead in clean versions."""

import ast
import itertools
import re
import time

import numpy as np
import pandas as pd
import pytest

from auditor.data import synthetic_prices
from auditor.templates import TEMPLATES, execute
from auditor.types import FILL_MODES
from auditor.universe import ALL_TICKERS, UNIVERSE_PATH, load_universe_prices

NAMES = sorted(TEMPLATES)
SEEDS = (0, 1)
FLAWED_KNOB_VALUES = {
    "fit_window": ("expanding", "full"),
    "split": ("time", "shuffled"),
    "embargo_days": (0, 10),
}


@pytest.fixture(scope="module")
def prices():
    # every universe ticker on one calendar, 2005-01-03 .. 2025-04
    return synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=1)


def knob_grid(inst):
    """All renderable knob combinations of an instance (universe kept at its default)."""
    axes = {"fill": FILL_MODES, "cost_model": ("none", "flat-5bps")}
    for k in inst.default_knobs:
        if k in FLAWED_KNOB_VALUES:
            axes[k] = FLAWED_KNOB_VALUES[k]
    for combo in itertools.product(*axes.values()):
        yield dict(zip(axes, combo, strict=True))


# ----------------------------------------------------------------------------- rendering


@pytest.mark.parametrize("name", NAMES)
def test_every_knob_combination_renders_valid_python(name):
    inst = TEMPLATES[name].sample(0)
    for knobs in knob_grid(inst):
        rc = inst.render(**knobs)
        ast.parse(rc.text)
        lines = rc.text.splitlines()
        assert {"fill", "costs"} <= set(rc.slot_lines)
        for slot, (first, last) in rc.slot_lines.items():
            assert 1 <= first <= last <= len(lines)
            body = lines[first - 1 : last]
            assert all("#" not in ln for ln in body), f"comment in slot {slot}"
        assert "${" not in rc.text, "unfilled parameter"


@pytest.mark.parametrize("name", NAMES)
def test_sampling_is_deterministic_and_varied(name):
    t = TEMPLATES[name]
    a, b = t.sample(3), t.sample(3)
    assert a.params == b.params and a.default_knobs == b.default_knobs
    assert a.render().text == b.render().text
    texts = {t.sample(s).render().text for s in range(8)}
    assert len(texts) >= 4, "sampling should vary parameters"


@pytest.mark.parametrize("name", NAMES)
def test_clean_defaults(name):
    inst = TEMPLATES[name].sample(0)
    k = inst.default_knobs
    assert k["fill"] in ("next_open", "next_close") and k["signal_lag"] == 0
    assert re.fullmatch(r"flat-\d+bps", k["cost_model"])
    assert k.get("fit_window", "expanding") == "expanding"
    assert k.get("split", "time") == "time"
    if "embargo_days" in k:
        assert k["embargo_days"] == inst.params["HORIZON"]


def test_unknown_knob_is_rejected():
    inst = TEMPLATES["ma_crossover"].sample(0)
    with pytest.raises(TypeError, match="does not accept"):
        inst.run(None, split="shuffled")


# ----------------------------------------------------------------------------- code == engine


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("fill", FILL_MODES)
@pytest.mark.parametrize("lag", [0, 1])
def test_code_backtest_cell_matches_engine_fill_timing(prices, name, seed, fill, lag):
    """With daily rebalancing the engine and the code's pandas cell must agree exactly on gross
    returns for close fills; for next_open they differ only by the known cross term (the
    engine's overnight weights have drifted intraday, the code's have not)."""
    inst = TEMPLATES[name].sample(seed)
    knobs = {"fill": fill, "cost_model": "none", "signal_lag": lag}
    twin = inst.run(prices, rebalance="daily", **knobs)
    ns = execute(inst.render(**knobs).text, prices)
    code = ns["gross_returns"].reindex(twin.gross_returns.index)
    assert code.notna().all()
    if fill != "next_open":
        np.testing.assert_allclose(code, twin.gross_returns, rtol=0, atol=1e-12)
        return
    cols = twin.weights.columns

    def frame(x):  # code objects as date x ticker frames aligned with the engine's columns
        x = x.to_frame(cols[0]) if isinstance(x, pd.Series) else x
        return x[cols].reindex(twin.weights.index)

    pos, close, open_ = frame(ns["position"]), frame(ns["close"]), frame(ns["open_"])
    r_on = (open_ / close.shift(1) - 1).reindex(twin.weights.index).fillna(0.0)
    r_id = (close / open_ - 1).reindex(twin.weights.index).fillna(0.0)
    drift = (twin.weights.shift(1) - pos.shift(1)).fillna(0.0)
    cross = (drift * r_on).sum(axis=1) * (1 + (pos * r_id).sum(axis=1))
    np.testing.assert_allclose(twin.gross_returns - code, cross, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", NAMES)
def test_code_cost_line_uses_the_knob_cost(prices, name):
    inst = TEMPLATES[name].sample(0)
    ns = execute(inst.render(cost_model="flat-7bps").text, prices)
    assert ns["COST_BPS"] == 7
    turnover = ns["position"].diff().abs()
    turnover = (turnover.sum(axis=1) if turnover.ndim == 2 else turnover).fillna(0.0)
    np.testing.assert_allclose(ns["gross_returns"] - ns["net_returns"], 7e-4 * turnover, atol=1e-15)
    no_cost = execute(inst.render(cost_model="none").text, prices)
    pd.testing.assert_series_equal(no_cost["net_returns"], no_cost["gross_returns"])
    # the engine charges the same order of cost (it also trades drift back, so a bit more)
    twin = inst.run(prices, cost_model="flat-7bps")
    code_cost = (ns["gross_returns"] - ns["net_returns"]).sum()
    twin_cost = (twin.gross_returns - twin.net_returns).sum()
    assert 0.8 * code_cost <= twin_cost <= 3.0 * code_cost


# ----------------------------------------------------------------------------- look-ahead


def _cuts(inst, prices):
    """Cut dates: two inside the period, month ends, and (ML) the days right after the split,
    where purge/embargo mistakes would show."""
    dates = prices.index.get_level_values("date").unique()
    start = pd.Timestamp(inst.params.get("SPLIT_DATE", inst.params["START"]))
    lo, hi = start + pd.DateOffset(years=1), min(pd.Timestamp(inst.params["END"]), dates[-1])
    span = dates[(dates > lo) & (dates < hi)]
    cuts = [span[len(span) // 3], span[2 * len(span) // 3]]
    month_ends = pd.Series(span, index=span).groupby(span.to_period("M")).max()
    cuts += list(month_ends.iloc[[0, len(month_ends) // 2]])
    if "SPLIT_DATE" in inst.params:
        after = dates[dates >= start]
        cuts += list(after[[0, 1, 3, 7]])
    return cuts


def _truncation_mismatch(inst, prices, **knobs) -> float:
    full, _ = inst.signal(prices, **knobs)
    worst = 0.0
    for cut in _cuts(inst, prices):
        part, _ = inst.signal(prices.loc[:cut], **knobs)
        a, b = part.loc[:cut], full.loc[:cut]
        assert a.index.equals(b.index)
        worst = max(worst, float((a - b).abs().max().max()))
    return worst


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("seed", SEEDS)
def test_clean_weights_do_not_depend_on_future_prices(prices, name, seed):
    """Weights up to day t, computed on prices truncated at t, equal the full-data weights."""
    assert _truncation_mismatch(TEMPLATES[name].sample(seed), prices) <= 1e-12


@pytest.mark.parametrize(
    "name, knobs",
    [
        ("pairs_zscore", {"fit_window": "full"}),
        ("vol_target", {"fit_window": "full"}),
        ("ml_logistic", {"fit_window": "full"}),
        ("ml_random_forest", {"fit_window": "full"}),
        ("ml_logistic", {"split": "shuffled"}),
        ("ml_random_forest", {"split": "shuffled"}),
    ],
)
def test_flawed_knobs_do_depend_on_future_prices(prices, name, knobs):
    """The same check catches full-sample-fit and shuffled-split variants (it has teeth)."""
    worst = max(_truncation_mismatch(TEMPLATES[name].sample(s), prices, **knobs) for s in SEEDS)
    assert worst > 1e-6


# ----------------------------------------------------------------------------- twin results


@pytest.mark.parametrize("name", NAMES)
def test_twin_runs_and_records_context(prices, name):
    inst = TEMPLATES[name].sample(0)
    t0 = time.perf_counter()
    r = inst.run(prices)
    elapsed = time.perf_counter() - t0
    assert len(r.trades) > 0
    assert r.meta["template"] == name and r.meta["knobs"] == inst.default_knobs
    assert r.meta["cost_model"] == inst.default_knobs["cost_model"]
    assert r.gross_returns.index[0] >= pd.Timestamp(inst.params["START"])
    assert r.gross_returns.index[-1] <= pd.Timestamp(inst.params["END"])
    if TEMPLATES[name].family == "ml":
        assert 0.0 <= r.meta["accuracy"] <= 1.0
        assert (r.weights.loc[: inst.params["SPLIT_DATE"]].iloc[:-1] == 0).all().all()
    assert elapsed < 3.0, f"{name} took {elapsed:.2f}s"


@pytest.mark.parametrize("name", NAMES)
def test_twin_exposure_stays_near_the_decided_weights(name):
    """Tolerance-band rebalancing keeps held positions (shorts included) near the decided
    weights; seed 2 / sample 7 once drifted a held short to 6x and wiped out."""
    px = synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=2)
    for s in (7, 0):
        inst = TEMPLATES[name].sample(s)
        r = inst.run(px)
        decided, _ = inst.signal(px)
        decided = decided.reindex(columns=r.weights.columns).fillna(0.0)
        # the band is checked at each fill, so between checks one day's move can add to it
        excess = r.weights.abs().sum(axis=1) - decided.abs().sum(axis=1).max()
        assert excess.max() <= 0.1 * r.weights.shape[1] + 0.25


def test_on_change_rebalancing_only_trades_when_weights_change(prices):
    inst = TEMPLATES["ma_crossover"].sample(0)
    weights, _ = inst.signal(prices)
    changes = int((weights.diff().abs().max(axis=1) > 1e-12).sum()) + 1
    r = inst.run(prices)
    assert r.meta["n_rebalances"] <= changes
    assert len(r.trades) < len(inst.run(prices, rebalance="daily").trades) or changes == len(
        weights
    )


@pytest.mark.skipif(not UNIVERSE_PATH.exists(), reason="run scripts/download_prices.py first")
@pytest.mark.parametrize("name", NAMES)
def test_templates_run_on_real_prices(name):
    real = load_universe_prices()
    for seed in SEEDS:
        r = TEMPLATES[name].sample(seed).run(real)
        assert len(r.trades) > 0
