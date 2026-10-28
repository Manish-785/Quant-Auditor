"""Bug injection: recipes, the one-detail check, line labels, effect tests and severity."""

import importlib.util
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from auditor import diagnostics as dg
from auditor.contracts import FLAW_TYPES
from auditor.data import synthetic_prices
from auditor.engine import backtest
from auditor.inject import (
    FLAWS,
    Degenerate,
    changed_slots,
    fix,
    inject,
    is_clean,
    make_pair,
    prepare,
)
from auditor.inject import effects as fx
from auditor.inject.checks import check_evidence, check_items, signatures
from auditor.templates import TEMPLATES, RenderedCode, TemplateInstance
from auditor.universe import UNIVERSE_PATH, load_universe_prices

CELLS = [(n, f) for n, t in sorted(TEMPLATES.items()) for f in t.bug_types]

# what the labelled line of the flawed code must contain: the flaw itself
FLAW_LINE = {
    "COSTS_MISSING": r"^net_returns = gross_returns$|^COST_BPS = 0$|^COMMISSION = 0$"
    r"|^bt = Backtest\(data, TargetPosition, cash=100_000, (commission=0\.0, )?trade_on_close",
    # the position lag, or (control filling at the next open) the close-to-close returns /
    # the library's trade_on_close
    "SAME_BAR_FILL": r"weights\.shift\(1\)|close / close\.shift\(1\)|^signal = weights$"
    r"|^TRADE_ON_CLOSE = True$",
    "LOOKAHEAD_SHIFT": r"center=True|shift\(-1\)|diff\(-1\)|bfill",
    "IN_SAMPLE_REPORT": r"^search_close = close$",
    "FULL_SAMPLE_FIT": r"np\.polyfit|vol\.mean\(\)|deviation\.std\(\)",
    "FWD_LABEL_OVERLAP": r"data\.index < (SPLIT_DATE|block\[0\])\]$",
    "SHUFFLED_CV": r"train_test_split\(.*shuffle=True",
    "HINDSIGHT_UNIVERSE": r"^TICKERS = \[",
}


def test_every_flaw_type_has_a_recipe_and_hosts():
    from auditor.contracts import GENERATED_FLAW_TYPES
    from auditor.templates import ALL_TEMPLATES, FUNDAMENTAL_TEMPLATES

    assert set(FLAWS) == set(GENERATED_FLAW_TYPES) == set(FLAW_TYPES)
    hosted = {f for t in ALL_TEMPLATES.values() for f in t.bug_types}
    assert hosted == set(FLAW_TYPES)  # every contract type has a template, no other
    pipeline = {f for t in FUNDAMENTAL_TEMPLATES.values() for f in t.bug_types}
    assert pipeline - {f for t in TEMPLATES.values() for f in t.bug_types} == {"PUBLICATION_LAG"}
    for family in {t.family for t in TEMPLATES.values()}:
        assert sum(t.family == family for t in TEMPLATES.values()) >= 2


# ----------------------------------------------------------------------------- recipes


@pytest.mark.parametrize("name, flaw", CELLS)
def test_recipe_changes_only_the_flaws_slots(name, flaw):
    """For many seeds: the control is clean, the flawed knobs are not, the texts differ only
    inside the flaw's slots, and the label line is inside the changed slot."""
    for seed in range(12):
        inst = prepare(TEMPLATES[name].sample(seed), (flaw,), np.random.default_rng(seed))
        flawed_k = inject(inst, (flaw,))
        control_k = fix(inst, flawed_k, (flaw,))
        assert is_clean(inst, control_k) and not is_clean(inst, flawed_k)
        a, b = inst.render(**flawed_k), inst.render(**control_k)
        changed = changed_slots(a, b)
        assert changed and set(changed) <= FLAWS[flaw].slots, changed
        for slot, (line, first, last) in changed.items():
            assert (first, last) == a.slot_lines[slot] and first <= line <= last
        label = min(changed.values())[0]
        text = a.text.splitlines()[label - 1].strip()
        assert re.search(FLAW_LINE[flaw], text), (seed, text)
        if flaw == "COSTS_MISSING" and inst.params["NO_COST_FORM"] != "absent":
            diff = [x for x, y in zip(a.text.splitlines(), b.text.splitlines(), strict=True)
                    if x != y]  # fmt: skip
            assert len(diff) == 1, diff  # zero / unused forms change exactly one line


def test_prepare_sets_up_flaws_that_need_it():
    rng = np.random.default_rng(0)
    inst = prepare(TEMPLATES["ma_crossover"].sample(0), ("IN_SAMPLE_REPORT",), rng)
    assert inst.params["OPTIMIZE"] and inst.default_knobs["oos_start"] == inst.params["SPLIT_DATE"]
    seed = next(s for s in range(200) if TEMPLATES["rsi_reversion"].sample(s).default_knobs[
        "fill"] == "next_close")  # fmt: skip
    inst = prepare(TEMPLATES["rsi_reversion"].sample(seed), ("LOOKAHEAD_SHIFT",), rng)
    assert inst.default_knobs["fill"] == "next_open"  # one-bar form: next-open fill
    inst = prepare(TEMPLATES["momentum"].sample(0), ("HINDSIGHT_UNIVERSE",), rng)
    assert 6 <= len(inst.params["HINDSIGHT_TICKERS"]) == len(inst.params["REFERENCE_TICKERS"])
    assert inst.default_knobs["universe"] == inst.params["REFERENCE_TICKERS"]  # stock control
    inst = prepare(TEMPLATES["momentum"].sample(0), ("COSTS_MISSING",), rng)
    assert f"flat-{inst.params['UNUSED_COST_BPS']:g}bps" == inst.default_knobs["cost_model"]
    with pytest.raises(ValueError, match="does not host"):
        prepare(TEMPLATES["ma_crossover"].sample(0), ("SHUFFLED_CV",), rng)


def test_fill_fix_restores_the_clean_fill():
    for seed in range(6):
        inst = TEMPLATES["momentum"].sample(seed)
        k = fix(inst, inject(inst, ("SAME_BAR_FILL",)), ("SAME_BAR_FILL",))
        assert k["fill"] == inst.default_knobs["fill"]


def test_changed_slots_rejects_differences_outside_slots():
    a = RenderedCode("x = 1\ny = 2\nz = 3\n", {"s": (2, 2)})
    b = RenderedCode("x = 9\ny = 5\nz = 3\n", {"s": (2, 2)})
    with pytest.raises(AssertionError, match="outside"):
        changed_slots(a, b)
    c = RenderedCode("x = 1\ny = 5\nw = 4\nz = 3\n", {"s": (2, 3)})
    assert changed_slots(c, a) == {"s": (2, 2, 3)}
    assert changed_slots(a, RenderedCode("x = 1\ny = 2\nz = 3\n", {"s": (2, 2)})) == {}


# ----------------------------------------------------------------------------- effect tests


def test_paired_sharpe_test_known_answers():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2010-01-01", periods=2000)
    r = pd.Series(rng.normal(0.0004, 0.01, len(idx)), idx)
    same = fx.paired_sharpe_test(r, r)
    assert same["delta"] == 0 and same["z"] == 0 and same["correlation"] == pytest.approx(1)
    better = fx.paired_sharpe_test(r + 0.0005, r)
    assert better["delta"] == pytest.approx(math.sqrt(252) * 0.0005 / r.std(), rel=1e-9)
    # correlation 1: Memmel's variance reduces to (dSR)^2 / (2n), so z = sqrt(2n)
    assert better["z"] == pytest.approx(math.sqrt(2 * len(r)))
    flat = fx.paired_sharpe_test(r * 0, r)
    assert flat["flawed"] == 0 and flat["correlation"] == 0
    for scaled in (r * 3, r * (1 + 1e-12)):  # the same Sharpe ratio: no difference
        t = fx.paired_sharpe_test(scaled, r)
        assert t["delta"] == 0 and t["z"] == 0


def test_paired_sharpe_test_has_the_right_size_under_the_null():
    """Two independent strategies with the same true Sharpe: |z| >= 2 about 5% of the time."""
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2010-01-01", periods=1000)
    hits = 0
    for _ in range(400):
        a = pd.Series(rng.normal(0.0003, 0.01, len(idx)), idx)
        b = pd.Series(0.5 * a + rng.normal(0.00015, 0.01 * math.sqrt(0.75), len(idx)), idx)
        hits += abs(fx.paired_sharpe_test(a, b)["z"]) >= 2
    assert 0.02 <= hits / 400 <= 0.09


def test_unpaired_and_accuracy_tests_known_answers():
    idx = pd.bdate_range("2010-01-01", periods=500)
    a = pd.Series(np.tile([0.01, -0.005], 250), idx)
    u = fx.unpaired_sharpe_test(a, a.iloc[:252])
    sa, sb = a.mean() / a.std(), a.iloc[:252].mean() / a.iloc[:252].std()
    se = math.sqrt((1 + sa**2 / 2) / 500 + (1 + sb**2 / 2) / 252)
    assert u["z"] == pytest.approx((sa - sb) / se)
    acc = fx.accuracy_test(0.60, 500, 0.52, 500, horizon=5)
    p = (0.60 * 100 + 0.52 * 100) / 200
    assert acc["z"] == pytest.approx(0.08 / math.sqrt(p * (1 - p) * (2 / 100)))
    assert acc["delta"] == pytest.approx(0.08)


def test_paired_accuracy_test_known_answers():
    idx = pd.bdate_range("2010-01-01", periods=400)
    a = pd.Series(np.tile([1.0, 1.0, 0.0, 1.0], 100), idx)
    b = pd.Series(np.tile([1.0, 0.0, 0.0, 1.0], 100), idx)
    t0 = fx.paired_accuracy_test(a, b, lag=0)
    d = (a - b).to_numpy()
    assert t0["delta"] == pytest.approx(0.25)
    assert t0["z"] == pytest.approx(d.mean() / (d.std() / math.sqrt(len(d))))
    # positively autocorrelated differences: a longer lag widens the standard error
    always = fx.paired_accuracy_test(a * 0 + 1, b * 0, lag=3)
    assert always["delta"] == 1 and always["z"] == math.inf
    c = pd.Series(np.repeat([1.0, 0.0], 200), idx)
    t5 = fx.paired_accuracy_test(c, b * 0, lag=5)
    assert abs(t5["z"]) < abs(fx.paired_accuracy_test(c, b * 0, lag=0)["z"])


@pytest.mark.parametrize(
    "delta, z, expected",
    [
        (0.09, 9.0, "low"),
        (0.3, 1.99, "low"),
        (0.1, 2.0, "medium"),
        (-0.3, -3.0, "low"),
        (0.5, 2.0, "high"),
        (-0.8, -5.0, "low"),
        (math.nan, 3.0, "low"),
        (0.6, -2.5, "low"),
    ],
)
def test_sharpe_severity_thresholds(delta, z, expected):
    assert fx.severity_from_effect({"metric": "sharpe", "delta": delta, "z": z}) == expected


def test_accuracy_severity_thresholds():
    sev = lambda d, z: fx.severity_from_effect({"metric": "accuracy", "delta": d, "z": z})  # noqa: E731
    assert (sev(0.019, 5), sev(0.03, 2.5), sev(0.05, 3), sev(0.08, 1.5), sev(-0.08, -4)) == (
        "low", "medium", "high", "low", "low",
    )  # fmt: skip


def test_restrict_rebases_equity_and_drops_earlier_trades():
    px = synthetic_prices(("A", "B"), n_days=300)
    dates = px.index.get_level_values("date").unique()
    w = pd.DataFrame({"A": 0.5, "B": -0.5}, index=dates)
    w.iloc[::20] = w.iloc[::20] * -1
    r = backtest(w, px, fill="next_close", cost_per_side=0.001, initial_capital=1e5,
                 meta={"report_start": str(dates[100].date())})  # fmt: skip
    cut = fx.restrict(r)
    assert cut.net_returns.index[0] == dates[100]
    assert cut.initial_capital == pytest.approx(r.equity.iloc[99])
    assert (pd.DatetimeIndex(cut.trades["date"]) >= dates[100]).all()
    pd.testing.assert_series_equal(cut.equity, r.equity.iloc[100:])


# ----------------------------------------------------------------------------- dataset checks


def _item(pid, role, code, flaw="COSTS_MISSING", line=2):
    findings = [] if role == "control" else [
        {"flaw_type": flaw, "line": line, "line_span": [2, 3], "severity": "low", "slots": ["c"]}
    ]  # fmt: skip
    return {"id": f"{pid}:{role}", "pair_id": pid, "template": "t", "family": "f", "role": role,
            "verdict": "clean" if role == "control" else "flawed", "code": code,
            "n_lines": len(code.splitlines()), "findings": findings, "knobs": {}, "params": {},
            "metrics": {}, "injected": [flaw]}  # fmt: skip


def test_check_items_finds_contradictions_and_bad_lines():
    ok = [_item("p", "flawed", "a\nb\nc\n"), _item("p", "control", "a\nB\nc\n")]
    assert check_items(ok)["errors"] == []
    clash = ok + [_item("q", "control", "a\nb\nc\n"), _item("q", "flawed", "x\ny\nz\n")]
    report = check_items(clash)
    assert report["contradictions"] == 1 and any("same code" in e for e in report["errors"])
    bad = [_item("p", "flawed", "a\nb\nc\n", line=9), _item("p", "control", "a\nB\nc\n")]
    assert any("outside" in e for e in check_items(bad)["errors"])


# ----------------------------------------------------------------------------- real prices

real = pytest.mark.skipif(not UNIVERSE_PATH.exists(), reason="run scripts/download_prices.py first")


@pytest.fixture(scope="module")
def prices():
    return load_universe_prices()


@real
@pytest.mark.parametrize("name, flaw", CELLS)
def test_make_pair_on_real_prices(prices, name, flaw):
    """Every cell: valid items; the label's severity is the cited diagnostic's severity, and
    the diagnostic's before/after are exactly the flawed and control items' numbers."""
    pair = make_pair(TEMPLATES[name], (flaw,), 1, prices, evidence=False)
    flawed, control = pair.items()
    assert check_items([flawed, control])["errors"] == []
    (f,) = flawed["findings"]
    assert f["flaw_type"] == flaw and control["metrics"]["n_trades"] >= 4
    if flaw == "LOOKAHEAD_SHIFT":  # measured against its true fix
        e = f["effect"]
        assert e["flawed"] == pytest.approx(pair.flawed_metrics["sharpe"], abs=1e-9)
        assert e["fixed"] == pytest.approx(pair.control_metrics["sharpe"], abs=1e-9)
        return
    report = check_evidence([flawed, {**control, "diagnostics": flawed["diagnostics"]}])
    assert [e for e in report["errors"] if "truncation" not in e] == [], report["errors"]
    ev = flawed["diagnostics"][f["diagnostic"]]
    assert dg.severity(ev) == f["severity"]
    if flaw == "COSTS_MISSING":
        low, high = ev["details"]["cost_range_bps"]
        assert 0 < low <= ev["details"]["cost_point_bps"] <= high


@real
@pytest.mark.parametrize(
    "name, flaws",
    [("rsi_reversion", ("LOOKAHEAD_SHIFT",)), ("ml_random_forest", ("SHUFFLED_CV",)),
     ("momentum", ("HINDSIGHT_UNIVERSE",)), ("vol_target", ("IN_SAMPLE_REPORT",)),
     ("ml_walk_forward", ("COSTS_MISSING", "SAME_BAR_FILL"))],
)  # fmt: skip
def test_full_evidence_is_consistent_with_labels(prices, name, flaws):
    """With all diagnostics on both items: same diagnostics for both, labels reproduced,
    clean control passes the truncation test, look-ahead detected."""
    flawed, control = make_pair(TEMPLATES[name], flaws, 2, prices).items()
    report = check_evidence([flawed, control])
    assert report["errors"] == []
    assert set(flawed["diagnostics"]) >= {"shift_test", "fill_lag_test", "cost_test",
                                          "truncation_test"}  # fmt: skip
    if "LOOKAHEAD_SHIFT" in flaws:
        assert flawed["diagnostics"]["truncation_test"]["after"] > 0


@real
def test_combined_flaws_get_one_finding_each(prices):
    pair = make_pair(TEMPLATES["reversal"], ("COSTS_MISSING", "SAME_BAR_FILL"), 3, prices)
    flawed, _ = pair.items()
    assert [f["flaw_type"] for f in flawed["findings"]] == ["COSTS_MISSING", "SAME_BAR_FILL"]
    lines = [f["line"] for f in flawed["findings"]]
    assert lines[0] != lines[1]
    assert flawed["findings"][1]["effect"]["metric"] == "sharpe"
    assert set(signatures(pair.items())) == {"COSTS_MISSING", "SAME_BAR_FILL"}


@real
def test_make_pair_is_reproducible_and_rejects_dead_instances(prices, monkeypatch):
    t = TEMPLATES["ml_random_forest"]
    a = make_pair(t, ("SHUFFLED_CV",), 5, prices).items()
    b = make_pair(t, ("SHUFFLED_CV",), 5, prices).items()
    assert json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
    monkeypatch.setattr(sys.modules["auditor.inject.pairs"], "MIN_TRADES", 10**9)
    with pytest.raises(Degenerate):
        make_pair(TEMPLATES["ma_crossover"], ("COSTS_MISSING",), 0, prices)


def _generator():
    spec = importlib.util.spec_from_file_location(
        "generate_pairs", Path(__file__).resolve().parents[2] / "scripts" / "generate_pairs.py"
    )
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    return gen


def test_generator_reuses_only_cells_made_with_the_same_code(tmp_path, monkeypatch):
    gen = _generator()
    path = tmp_path / "cells" / "t__F.jsonl"
    assert gen._load_cell(path, "v1") is None
    gen._write_cell(path, [{"a": 1}, {"a": 2}], {"n": 1, "code_version": "v1"})
    items, head = gen._load_cell(path, "v1")
    assert items == [{"a": 1}, {"a": 2}] and head["n"] == 1
    assert gen._load_cell(path, "v2") is None  # other code: regenerate
    monkeypatch.setattr(gen, "EQUIVALENT_VERSIONS", {"v2": frozenset({"v1"})})
    assert gen._load_cell(path, "v2")[1]["code_version"] == "v2"
    # data and library versions: a cell without one is refused unless explicitly accepted
    assert gen._load_cell(path, "v1", "d1") is None
    assert gen._load_cell(path, "v1", "d1", accept_unverified=True) is not None
    gen._write_cell(path, [{"a": 1}, {"a": 2}], {"n": 1, "code_version": "v1",
                                                 "data_version": "d1"})  # fmt: skip
    assert gen._load_cell(path, "v1", "d1") is not None and gen._load_cell(path, "v1", "d2") is None
    assert len(gen.code_version()) == 16


def test_files_left_out_of_the_code_version_cannot_change_a_pair():
    gen = _generator()
    shaping = [p for pat in gen.CODE_FILES for p in gen.ROOT.glob(pat) if p.suffix == ".py"]
    for path in shaping:
        if path.relative_to(gen.ROOT).as_posix() in gen.CODE_EXCLUDE:
            continue
        text = path.read_text()
        assert "inject.checks" not in text and "costs.impact" not in text, path
        assert "from auditor.inject import checks" not in text, path


def test_generator_extends_a_cell_with_the_same_pairs(monkeypatch):
    from auditor.data import synthetic_prices
    from auditor.universe import ALL_TICKERS

    gen = _generator()
    monkeypatch.setattr(gen, "_PRICES", synthetic_prices(ALL_TICKERS, 5300, "2005-01-03", 1))
    full, _ = gen.run_cell("ma_crossover", ("COSTS_MISSING",), 2, "v")
    tail, _ = gen.run_cell("ma_crossover", ("COSTS_MISSING",), 2, "v", start=1)
    assert json.dumps(full[2:], sort_keys=True) == json.dumps(tail, sort_keys=True)


def test_measuring_diagnostics_match_the_contract():
    from auditor.contracts import FLAW_DIAGNOSTICS
    from auditor.inject.pairs import LOOKAHEAD_EVIDENCE, MEASURED_BY

    for flaw, diag in MEASURED_BY.items():
        assert diag in FLAW_DIAGNOSTICS[flaw]
    assert set(LOOKAHEAD_EVIDENCE) == set(FLAW_DIAGNOSTICS["LOOKAHEAD_SHIFT"])
    assert set(MEASURED_BY) | {"LOOKAHEAD_SHIFT", "PUBLICATION_LAG"} == set(FLAW_TYPES)


def test_momentum_lookahead_ranks_on_the_latest_month():
    """With SKIP=1, back-filled or shifted targets would only use month-old data (no
    look-ahead at all), so prepare() ranks on the latest month."""
    for seed in range(40):
        inst = TEMPLATES["momentum"].sample(seed)
        if inst.params["SKIP"] == 1:
            break
    out = prepare(inst, ("LOOKAHEAD_SHIFT",), np.random.default_rng(0))
    assert out.params["SKIP"] == 0


def test_generator_code_version_covers_the_diagnostics():
    gen = _generator()
    covered = {p.as_posix() for pat in gen.CODE_FILES for p in gen.ROOT.glob(pat)}
    root = gen.ROOT.as_posix()
    for f in (
        "auditor/diagnostics/__init__.py",
        "auditor/types.py",
        "auditor/inject/pairs.py",
        "auditor/engine.py",
        "auditor/costs/fees.py",
        "data/fees/fees-v2026.10.json",
    ):
        assert f"{root}/{f}" in covered, f  # fmt: skip


@real
@pytest.mark.parametrize("name", [n for n, t in sorted(TEMPLATES.items())
                                  if "LOOKAHEAD_SHIFT" in t.bug_types])  # fmt: skip
def test_every_injected_lookahead_uses_future_data(prices, name):
    """The truncation test fires on every injected look-ahead (all forms, after prepare) and
    never on the prepared clean instance."""
    t = TEMPLATES[name]
    for seed in range(4):
        inst = prepare(t.sample(300 + seed), ("LOOKAHEAD_SHIFT",), np.random.default_rng(seed))
        flawed = TemplateInstance(t, inst.params, inject(inst, ("LOOKAHEAD_SHIFT",)))
        assert dg.truncation_test(flawed, prices)["after"] > 0, (
            seed,
            inst.params["LOOKAHEAD_FORM"],
        )
        assert dg.truncation_test(inst, prices)["after"] == 0
