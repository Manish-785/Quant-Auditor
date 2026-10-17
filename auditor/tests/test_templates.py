"""Strategy templates: rendering, code-vs-engine agreement, no look-ahead in clean versions."""

import ast
import itertools
import re
import time

import numpy as np
import pandas as pd
import pytest

from auditor.data import synthetic_prices
from auditor.templates import TEMPLATES, TemplateInstance, execute
from auditor.templates.blocks import NO_COST_FORMS
from auditor.types import FILL_MODES
from auditor.universe import ALL_TICKERS, HINDSIGHT_WINNERS, UNIVERSE_PATH, load_universe_prices

NAMES = sorted(TEMPLATES)
# the tests that read the pandas backtest cell's variables (position, gross_returns); the
# library-style templates have their own in test_library.py
PANDAS = [n for n in NAMES if TEMPLATES[n].code_style == "pandas"]
SEEDS = (0, 1)
FLAWED_KNOB_VALUES = {
    "fit_window": ("expanding", "full"),
    "split": ("time", "shuffled"),
    "embargo_days": (0, 10),
    "lookahead": (False, True),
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
    if "oos_start" in inst.default_knobs:
        axes["oos_start"] = (None, inst.params["SPLIT_DATE"])
    for combo in itertools.product(*axes.values()):
        yield dict(zip(axes, combo, strict=True))


# ----------------------------------------------------------------------------- rendering


def seeds_with(name, optimize, n=1):
    """The first ``n`` sample seeds whose instance does (or does not) run a parameter search."""
    t, out = TEMPLATES[name], []
    for s in range(200):
        if bool(t.sample(s).params.get("OPTIMIZE")) == optimize:
            out.append(s)
            if len(out) == n:
                return out
    raise AssertionError(f"no {name} sample with OPTIMIZE={optimize}")


SEARCHES = [n for n in NAMES if TEMPLATES[n].family != "ml"]


@pytest.mark.parametrize("name", NAMES)
def test_every_knob_combination_renders_valid_python(name):
    seeds = [0, *seeds_with(name, True)] if name in SEARCHES else [0]
    for knobs, inst in ((k, i) for i in map(TEMPLATES[name].sample, seeds) for k in knob_grid(i)):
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
    assert k["lookahead"] is False
    if "embargo_days" in k:
        assert k["embargo_days"] == inst.params["HORIZON"]
    if name in SEARCHES:
        for s in (*seeds_with(name, True), *seeds_with(name, False)):
            i = TEMPLATES[name].sample(s)
            expected = i.params["SPLIT_DATE"] if i.params["OPTIMIZE"] else None
            assert i.default_knobs["oos_start"] == expected


def test_unknown_knob_is_rejected():
    inst = TEMPLATES["ma_crossover"].sample(0)
    with pytest.raises(TypeError, match="does not accept"):
        inst.run(None, split="shuffled")


# ----------------------------------------------------------------------------- code == engine


@pytest.mark.parametrize("name", PANDAS)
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


@pytest.mark.parametrize("name", PANDAS)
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


def _cuts(inst, prices, **knobs):
    """Cut dates in the reported period (weights before it are never reported: a clean
    parameter search may use in-sample data for them): two inside the period, month ends,
    and the days right after the start of the reported period (ML test start / search split),
    where purge, embargo or search-window mistakes would show."""
    dates = prices.index.get_level_values("date").unique()
    start = inst.report_start(**knobs)
    lo, hi = start + pd.DateOffset(years=1), min(pd.Timestamp(inst.params["END"]), dates[-1])
    span = dates[(dates > lo) & (dates < hi)]
    cuts = [span[len(span) // 3], span[2 * len(span) // 3]]
    month_ends = pd.Series(span, index=span).groupby(span.to_period("M")).max()
    cuts += list(month_ends.iloc[[0, len(month_ends) // 2]])
    if start > pd.Timestamp(inst.params["START"]):
        after = dates[dates >= start]
        cuts += list(after[[0, 1, 3, 7]])
        if "RETRAIN_EVERY" in inst.params:  # walk-forward retrain boundaries
            r = inst.params["RETRAIN_EVERY"]
            cuts += [after[i] for i in (r - 1, r, r + 1, 2 * r, 3 * r + 1) if i < len(after)]
    return cuts


def _truncation_mismatch(inst, prices, crash_is_mismatch=False, **knobs) -> float:
    """Largest change in the reported period's weights up to each cut date when prices after
    the cut are removed. With ``crash_is_mismatch``, code that fails on truncated data counts
    as depending on the future (a centred window can leave no usable test rows)."""
    full, _ = inst.signal(prices, **knobs)
    start = inst.report_start(**knobs)
    worst = 0.0
    for cut in _cuts(inst, prices, **knobs):
        try:
            part, _ = inst.signal(prices.loc[:cut], **knobs)
        except ValueError:
            if not crash_is_mismatch:
                raise
            return float("inf")
        a, b = part.loc[start:cut], full.loc[start:cut]
        assert a.index.equals(b.index) and len(a)
        worst = max(worst, float((a - b).abs().max().max()))
    return worst


def _clean_seeds(name):
    return [*SEEDS, *seeds_with(name, True)] if name in SEARCHES else list(SEEDS)


@pytest.mark.parametrize("name", NAMES)
def test_clean_weights_do_not_depend_on_future_prices(prices, name):
    """Reported weights up to day t, computed on prices truncated at t, equal the full-data
    weights (with and without a parameter search)."""
    for seed in _clean_seeds(name):
        assert _truncation_mismatch(TEMPLATES[name].sample(seed), prices) <= 1e-12, seed


@pytest.mark.parametrize(
    "name, knobs",
    [
        ("pairs_zscore", {"fit_window": "full"}),
        ("vol_target", {"fit_window": "full"}),
        ("zscore_reversion", {"fit_window": "full"}),
        ("ml_logistic", {"fit_window": "full"}),
        ("ml_random_forest", {"fit_window": "full"}),
        ("ml_walk_forward", {"fit_window": "full"}),
        ("ml_logistic", {"split": "shuffled"}),
        ("ml_random_forest", {"split": "shuffled"}),
        *((n, {"lookahead": True}) for n in NAMES),
    ],
)
def test_flawed_knobs_do_depend_on_future_prices(prices, name, knobs):
    """The same check catches flawed variants that use future prices (it has teeth). A missing
    purge (``embargo_days=0``) is not listed: it changes the training set by a few rows per
    retrain, which rarely flips a binary prediction on the cut day."""
    worst = max(
        _truncation_mismatch(TEMPLATES[name].sample(s), prices, crash_is_mismatch=True, **knobs)
        for s in _clean_seeds(name)
    )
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
        assert (r.weights.loc[: inst.report_start()].iloc[:-1] == 0).all().all()
    assert pd.Timestamp(r.meta["report_start"]) == inst.report_start()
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


# ----------------------------------------------------------------------------- code forms


def _with_params(inst, **params):
    return TemplateInstance(inst.template, {**inst.params, **params}, inst.default_knobs)


@pytest.mark.parametrize("name", PANDAS)
def test_every_missing_cost_form_charges_nothing(prices, name):
    """All three COSTS_MISSING code forms leave net returns equal to gross returns; the clean
    named-cost style subtracts exactly what the inline style does."""
    base = TEMPLATES[name].sample(0)
    for style, forms in NO_COST_FORMS.items():
        for form in forms:
            inst = _with_params(base, COST_STYLE=style, NO_COST_FORM=form)
            ns = execute(inst.render(cost_model="none").text, prices)
            pd.testing.assert_series_equal(ns["net_returns"], ns["gross_returns"])
        ns = execute(
            _with_params(base, COST_STYLE=style).render(cost_model="flat-7bps").text, prices
        )
        turnover = ns["position"].diff().abs()
        turnover = (turnover.sum(axis=1) if turnover.ndim == 2 else turnover).fillna(0.0)
        np.testing.assert_allclose(ns["gross_returns"] - ns["net_returns"], 7e-4 * turnover)
    bad = _with_params(base, COST_STYLE="inline", NO_COST_FORM="unused")
    with pytest.raises(ValueError, match="named"):
        bad.render(cost_model="none")


@pytest.mark.parametrize("name", SEARCHES)
def test_parameter_search_picks_the_best_in_sample_grid_point(prices, name):
    """The searched parameters maximise the quick Sharpe on the searched data only; the
    report covers exactly the period after the split; without the split (the flaw) the search
    and report use everything."""
    inst = TEMPLATES[name].sample(seeds_with(name, True)[0])
    split = pd.Timestamp(inst.params["SPLIT_DATE"])
    for oos in (inst.params["SPLIT_DATE"], None):
        ns = execute(inst.render(oos_start=oos).text, prices)
        searched = ns["search_close"]
        assert searched.index.max() < split if oos else searched.index.equals(ns["close"].index)
        scores = {p: ns["quick_sharpe"](ns["make_weights"](searched, *p), searched)
                  for p in ns["GRID"]}  # fmt: skip
        finite = {p: v for p, v in scores.items() if np.isfinite(v)}
        best = max(finite.values())
        chosen = tuple(ns[n] for n in _search_names(inst))
        assert scores[chosen] == best
        report = ns["report_returns"]
        assert report.index.min() >= split if oos else report.index.equals(ns["net_returns"].index)
        assert inst.report_start(oos_start=oos) == (
            split if oos else pd.Timestamp(inst.params["START"])
        )


def _search_names(inst):
    line = next(ln for ln in inst.render().text.splitlines() if "= max(GRID" in ln)
    return [n.strip() for n in line.split("=")[0].split(",")]


@pytest.mark.parametrize("name", NAMES)
def test_code_report_covers_the_reported_period(prices, name):
    for seed in _clean_seeds(name):
        inst = TEMPLATES[name].sample(seed)
        ns = execute(inst.render().text, prices)
        report = ns.get("report_returns", ns.get("test_returns"))
        assert report.index.min() == ns["net_returns"].loc[inst.report_start() :].index.min()


@pytest.mark.skipif(not UNIVERSE_PATH.exists(), reason="run scripts/download_prices.py first")
@pytest.mark.parametrize("name", NAMES)
def test_flawed_variants_run_on_real_prices(name):
    real = load_universe_prices()
    t = TEMPLATES[name]
    for seed in _clean_seeds(name):
        inst = t.sample(seed)
        flawed = {"lookahead": True, "cost_model": "none", "fill": "same_close"}
        if "fit_window" in inst.default_knobs:
            flawed["fit_window"] = "full"
        if "embargo_days" in inst.default_knobs:
            flawed["embargo_days"] = 0
        if inst.params.get("OPTIMIZE"):
            flawed["oos_start"] = None
        r = inst.run(real, **flawed)
        assert len(r.trades) > 0


def _forms(name):
    """Every LOOKAHEAD_FORM the template samples, with a seed for each."""
    out = {}
    for seed in range(100):
        out.setdefault(TEMPLATES[name].sample(seed).params["LOOKAHEAD_FORM"], seed)
    return out


@pytest.mark.parametrize("name", NAMES)
def test_every_lookahead_form_changes_the_reported_weights(prices, name):
    for form, seed in _forms(name).items():
        inst = TEMPLATES[name].sample(seed)
        start = inst.report_start()
        clean, _ = inst.signal(prices)
        flawed, _ = inst.signal(prices, lookahead=True)
        diff = (clean.loc[start:] - flawed.loc[start:]).abs().max().max()
        assert diff > 1e-6, (form, seed)


@pytest.mark.parametrize("name", PANDAS)
def test_code_matches_engine_for_flawed_and_searched_variants(prices, name):
    """Code and twin agree on gross returns (daily rebalancing, close fills) for searched
    instances, look-ahead, a stock universe with late listings, and the full-sample search."""
    t = TEMPLATES[name]
    seeds = [0, *seeds_with(name, True)] if name in SEARCHES else [0, 1]
    for seed in seeds:
        inst = t.sample(seed)
        variants = [{"lookahead": True}]
        if inst.params.get("OPTIMIZE"):
            variants.append({"oos_start": None})
        if "universe" in inst.default_knobs:
            variants.append({"universe": list(HINDSIGHT_WINNERS)})
        for v in variants:
            knobs = {"fill": "next_close", "cost_model": "none", **v}
            twin = inst.run(prices, rebalance="daily", **knobs)
            code = execute(inst.render(**knobs).text, prices)["gross_returns"]
            np.testing.assert_allclose(
                code.reindex(twin.gross_returns.index), twin.gross_returns, rtol=0, atol=1e-12
            )


def test_reversal_holds_exactly_k_names_on_ties():
    """Tied returns at the boundary must not add extra longs or shorts."""
    dates = pd.bdate_range("2015-01-01", periods=40)
    inst = TEMPLATES["reversal"].sample(0)
    close = pd.DataFrame(100.0, index=dates, columns=list("ABCDEF"))
    close.iloc[5:, :] = [[101.0, 101.0, 101.0, 99.0, 99.0, 99.0]] * (len(dates) - 5)
    for long_short in (False, True):
        params = {**inst.params, "LONG_SHORT": long_short}
        code = TemplateInstance(inst.template, params, inst.default_knobs).render().text
        ns = execute(code.split("# %% signal")[1].split("weights = make_weights")[0], {})
        row = ns["make_weights"](close, 1, 2).iloc[5]
        assert (row > 0).sum() == 2 and (row < 0).sum() == (2 if long_short else 0)
        assert row.abs().sum() == pytest.approx(2.0 if long_short else 1.0)
