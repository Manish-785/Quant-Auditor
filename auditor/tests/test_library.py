"""Library-style templates (backtesting.py) and the fill-balanced SAME_BAR_FILL controls."""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("backtesting")

from auditor.costs import parse_cost_model  # noqa: E402
from auditor.data import synthetic_prices  # noqa: E402
from auditor.inject import fix, inject, prepare  # noqa: E402
from auditor.sft.splits import split_of  # noqa: E402
from auditor.templates import TEMPLATES, TemplateInstance, execute  # noqa: E402
from auditor.types import FILL_MODES  # noqa: E402
from auditor.universe import ALL_TICKERS  # noqa: E402

LIB = sorted(n for n, t in TEMPLATES.items() if t.code_style == "library")


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=1)


def _sharpe(r):
    return np.sqrt(252) * r.mean() / r.std()


def test_library_templates_are_registered():
    assert LIB == ["ma_crossover_lib", "rsi_reversion_lib"]


@pytest.mark.parametrize("name", LIB)
@pytest.mark.parametrize("fill", FILL_MODES)
@pytest.mark.parametrize("cost", ["none", "flat-10bps"])
def test_library_code_matches_the_twin(prices, name, fill, cost):
    """backtesting.py and the engine twin agree on the reported returns (long-only targets,
    same capital, commission per side = the flat cost): the labels' severities, measured on
    the twin, describe what the code prints."""
    for seed in (0, 1, 2):
        inst = TEMPLATES[name].sample(seed)
        knobs = {"fill": fill, "cost_model": cost}
        ns = execute(inst.render(**knobs).text, prices)
        twin = inst.run(prices, **knobs)
        start = inst.report_start(**knobs)
        code = ns["report_returns"]
        ref = twin.net_returns.loc[start:]
        a, b = code.align(ref, join="inner")
        assert len(a) == len(ref)
        assert abs(_sharpe(a) - _sharpe(b)) < 0.02, (seed, _sharpe(a), _sharpe(b))
        assert np.corrcoef(a, b)[0, 1] > 0.995


@pytest.mark.parametrize("name", LIB)
def test_library_fill_and_cost_lines(name):
    inst = TEMPLATES[name].sample(0)
    text = {f: inst.render(fill=f).text for f in FILL_MODES}
    assert "TRADE_ON_CLOSE = False" in text["next_open"]
    assert "TRADE_ON_CLOSE = True" in text["same_close"]
    assert "signal = weights\n" in text["same_close"]
    assert "signal = weights.shift(1)" in text["next_close"]
    assert "TRADE_ON_CLOSE = True" in text["next_close"]
    bps = parse_cost_model(inst.default_knobs["cost_model"]).flat_bps
    assert repr(bps / 10_000) in inst.render().text
    for style, forms in {
        "inline": ("absent", "zero"),
        "named": ("absent", "zero", "unused"),
    }.items():
        for form in forms:
            params = {**inst.params, "COST_STYLE": style, "NO_COST_FORM": form}
            t = TemplateInstance(inst.template, params, inst.default_knobs)
            code = t.render(cost_model="none").text
            call = next(ln for ln in code.splitlines() if ln.startswith("bt = Backtest("))
            assert (
                "commission=" not in call
                or "commission=0.0" in call
                or ("commission=COMMISSION" in call and "COMMISSION = 0\n" in code)
            ), (style, form, call)


@pytest.mark.parametrize("name", LIB)
def test_missing_costs_change_nothing_but_the_cost(prices, name):
    inst = TEMPLATES[name].sample(1)
    for form, style in (("absent", "inline"), ("zero", "named"), ("unused", "named")):
        t = TemplateInstance(inst.template, {**inst.params, "COST_STYLE": style,
                                             "NO_COST_FORM": form}, inst.default_knobs)  # fmt: skip
        free = execute(t.render(cost_model="none").text, prices)["net_returns"]
        ref = execute(inst.render(cost_model="none").text, prices)["net_returns"]
        pd.testing.assert_series_equal(free, ref)


def test_same_bar_fill_controls_keep_the_clean_fill():
    """The control of a SAME_BAR_FILL pair fills as the clean instance does (next open or
    next close), so a fill mode alone does not hint at the label (gen-v1 always used the
    next close)."""
    rng = np.random.default_rng(0)
    fills = []
    for name in ("ma_crossover", "momentum", "ma_crossover_lib"):
        for seed in range(30):
            inst = prepare(TEMPLATES[name].sample(seed), ("SAME_BAR_FILL",), rng)
            flawed = inject(inst, ("SAME_BAR_FILL",))
            control = fix(inst, flawed, ("SAME_BAR_FILL",))
            assert flawed["fill"] == "same_close"
            assert control["fill"] == inst.default_knobs["fill"]
            fills.append(control["fill"])
    assert 0.3 < np.mean([f == "next_open" for f in fills]) < 0.7


def test_teacher_fixes_a_same_bar_fill_one_bar_later():
    from auditor.env.teacher import fix_edits

    for name in ("ma_crossover", "ma_crossover_lib"):
        t = TEMPLATES[name]
        seed = next(s for s in range(100) if t.sample(s).default_knobs["fill"] == "next_open")
        inst = prepare(t.sample(seed), ("SAME_BAR_FILL",), np.random.default_rng(0))
        fk = inject(inst, ("SAME_BAR_FILL",))
        ck = fix(inst, fk, ("SAME_BAR_FILL",))
        rc = inst.render(**fk)
        lo, hi = rc.slot_lines["fill"]
        flawed = {"template": name, "params": inst.params, "knobs": fk,
                  "findings": [{"flaw_type": "SAME_BAR_FILL", "slots": ["fill"],
                                "slot_spans": {"fill": [lo, hi]}}]}  # fmt: skip
        control = {"template": name, "params": inst.params, "knobs": ck}
        edits = fix_edits(flawed, control, "SAME_BAR_FILL")
        want = "\n".join(inst.render(**{**fk, "fill": "next_close"}).lines_of("fill"))
        assert edits[0] == {"line": lo, "new": want}
        assert want != "\n".join(inst.render(**ck).lines_of("fill"))  # not the control's


def test_the_held_out_strategy_is_held_out_in_both_styles():
    for name in ("rsi_reversion", "rsi_reversion_lib", "low_vol"):
        assert (
            split_of({"template": name, "family": TEMPLATES[name].family, "pair_id": "x"}) == "test"
        )
    for name in ("ma_crossover", "ma_crossover_lib"):
        assert split_of({"template": name, "family": "single_asset", "pair_id": "x"}) != "test"
