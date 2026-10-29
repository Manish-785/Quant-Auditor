"""Fundamental templates and PUBLICATION_LAG (auditor/templates/fundamental.py): on Arpita's
point-in-time table and synthetic prices for its companies (the real prices are a download)."""

import json
import re

import numpy as np
import pytest

from auditor.fundamentals import FUNDAMENTALS_PATH, load_fundamentals

pytestmark = pytest.mark.skipif(not FUNDAMENTALS_PATH.exists(), reason="no fundamentals table")


@pytest.fixture(scope="module")
def fprices():
    from auditor.data import synthetic_prices
    from auditor.fundamentals import fundamentals_tickers

    return synthetic_prices(fundamentals_tickers(), n_days=252 * 16, start="2010-01-04", seed=1)


def _templates():
    from auditor.templates import FUNDAMENTAL_TEMPLATES

    return FUNDAMENTAL_TEMPLATES


def test_registered_apart_from_the_auditor_templates():
    from auditor.templates import ALL_TEMPLATES, TEMPLATES

    assert set(_templates()) == {"quality_roe", "profitability"}
    assert not set(_templates()) & set(TEMPLATES)
    assert set(ALL_TEMPLATES) == set(TEMPLATES) | set(_templates())


@pytest.mark.parametrize("name", ["quality_roe", "profitability"])
def test_lag_changes_only_the_dating_line(name):
    for seed in range(6):
        inst = _templates()[name].sample(seed)
        clean, flawed = inst.render(), inst.render(pub_lag=True)
        a, b = clean.text.splitlines(), flawed.text.splitlines()
        diff = [i + 1 for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
        assert diff == [clean.slot_lines["pit_date"][0]]
        assert re.search(r"available_from|filed_date", a[diff[0] - 1])
        assert "period_end" in b[diff[0] - 1] and "filed" not in b[diff[0] - 1]


@pytest.mark.parametrize("name", ["quality_roe", "profitability"])
def test_clean_code_is_point_in_time_and_the_lag_is_not(name, fprices):
    """Weights up to a date never change when the facts filed after it are removed (clean);
    with the lag they do for some instance and date."""
    from auditor.templates.base import BACKTEST_MARKER, execute

    facts = load_fundamentals()
    leaked = 0
    for seed in range(4):
        inst = _templates()[name].sample(seed)
        for lag in (False, True):
            code = inst.render(pub_lag=lag).text
            full = execute(code, fprices, BACKTEST_MARKER, {"fundamentals": facts})["weights"]
            for q in (0.35, 0.7):
                cut = full.index[int(len(full) * q)]
                part = execute(code, fprices.loc[:cut], BACKTEST_MARKER,
                               {"fundamentals": facts[facts["available_from"] <= cut]})["weights"]  # fmt: skip
                same = np.allclose(full.loc[:cut].fillna(0).to_numpy(),
                                   part.reindex(full.loc[:cut].index).fillna(0).to_numpy())  # fmt: skip
                if not lag:
                    assert same, (seed, str(cut.date()))
                leaked += not same if lag else 0
    assert leaked > 0


def test_filed_next_day_equals_available_from_on_trading_days():
    import pandas as pd

    f = load_fundamentals()
    nxt = f["filed_date"] + pd.offsets.BDay(1)
    # equal except on exchange holidays (then the next trading day is the same for both)
    assert (nxt == f["available_from"]).mean() > 0.97
    assert (nxt <= f["available_from"]).all()


@pytest.mark.parametrize("flaws", [("PUBLICATION_LAG",), ("COSTS_MISSING", "SAME_BAR_FILL")])
def test_pairs_label_the_flaw_and_pass_the_dataset_checks(flaws, fprices):
    from auditor.inject import make_pair
    from auditor.inject.checks import check_evidence, check_items

    pair = make_pair(_templates()["quality_roe"], flaws, 2, fprices, evidence=True)
    items = json.loads(json.dumps(pair.items()))
    assert check_items(items)["errors"] == []
    assert check_evidence(items)["errors"] == []
    assert sorted(f["flaw_type"] for f in items[0]["findings"]) == sorted(flaws)
    if flaws == ("PUBLICATION_LAG",):
        f = items[0]["findings"][0]
        assert f["diagnostic"] == "truncation_test" and f["slots"] == ["pit_date"]
        assert "universe_test" not in items[0]["diagnostics"]  # no hindsight flaw hosted


def test_reading_notes_and_checklist_differ_only_at_the_dating(fprices):
    from auditor.env.reading import reading_notes
    from auditor.env.teacher import checklist
    from auditor.inject import make_pair

    fl, ct = json.loads(json.dumps(
        make_pair(_templates()["profitability"], ("PUBLICATION_LAG",), 3, fprices,
                  evidence=False).items()))  # fmt: skip
    a, b = reading_notes(fl), reading_notes(ct)
    assert [x.split(" (")[0] for x, y in zip(a, b, strict=True) if x != y] == ["Fundamentals dating"]
    assert checklist(fl).endswith(f"Flaws: PUBLICATION_LAG (line {fl['findings'][0]['line']}).")
    assert checklist(ct).endswith("No flaw.")


def test_datashim_serves_only_facts_public_on_the_cut(tmp_path):
    import importlib.util

    import pandas as pd

    from auditor.sandbox import SHIM

    spec = importlib.util.spec_from_file_location("_shim_test", SHIM)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    shim.install({"fundamentals": str(FUNDAMENTALS_PATH), "cut": "2015-06-30",
                  "requests_path": str(tmp_path / "req.jsonl")})  # fmt: skip
    got = shim.fundamentals()
    assert got["available_from"].max() <= pd.Timestamp("2015-06-30")
    full = load_fundamentals()
    assert len(got) == int((full["available_from"] <= pd.Timestamp("2015-06-30")).sum())
    assert '"served"' in (tmp_path / "req.jsonl").read_text()


def test_liquid_list_is_the_documented_rule_on_pre_2011_data():
    from auditor.fundamentals import FUND_PRICES_PATH, LIQUID_2010, fundamentals_tickers

    assert set(LIQUID_2010) <= set(fundamentals_tickers()) and len(LIQUID_2010) > 100
    for seed in range(5):
        assert set(_templates()["quality_roe"].sample(seed).params["UNIVERSE"]) <= set(LIQUID_2010)
    if FUND_PRICES_PATH.exists():  # the downloaded prices (not on every machine)
        from auditor.fundamentals import liquid_tickers

        assert list(LIQUID_2010) == liquid_tickers()


@pytest.mark.parametrize("form", ["period_end_month", "period_end_bday15"])
def test_v6_lag_forms_change_only_the_dating_line_and_read_as_early(form):
    """The v6 training forms of the lag: one line differs from the control, and the reading
    note says the facts come before the filing deadline."""
    from auditor.env.reading import _pit_date

    inst = _templates()["quality_roe"].sample(4)
    inst.params["LAG_FORM"] = form
    clean, flawed = inst.render(), inst.render(pub_lag=True)
    a, b = clean.text.splitlines(), flawed.text.splitlines()
    diff = [i + 1 for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y]
    assert diff == [clean.slot_lines["pit_date"][0]]
    line = b[diff[0] - 1]
    assert "period_end" in line and ("MonthEnd" in line or "BDay(15)" in line)
    note = _pit_date((diff[0], diff[0]), [line])
    assert "10-Q is filed up to 45 days" in note and "available_from" not in note


def test_v6_generator_draws_the_four_lag_forms():
    import importlib.util

    from auditor import templates
    from auditor.templates.fundamental import LAG_FORMS, MORE_LAG_FORMS

    spec = importlib.util.spec_from_file_location(
        "gfp", templates.__file__.replace("auditor/templates/__init__.py",
                                          "scripts/generate_fundamental_pairs.py"))  # fmt: skip
    gfp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gfp)
    t = gfp.with_lag_forms(_templates()["quality_roe"], LAG_FORMS + MORE_LAG_FORMS)
    seen = {t.sample(seed).params["LAG_FORM"] for seed in range(40)}
    assert seen == set(LAG_FORMS + MORE_LAG_FORMS)
    assert _templates()["quality_roe"].sample(3).params["LAG_FORM"] in LAG_FORMS
