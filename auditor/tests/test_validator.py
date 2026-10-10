"""Statistical validator (section 6.4): known answers from the papers, hand computations and
point-in-time checks."""

import json
import math
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from auditor.data import synthetic_prices
from auditor.inject import effects as fx
from auditor.templates import TEMPLATES, TemplateInstance
from auditor.universe import ALL_TICKERS
from auditor.validator import factors as ff
from auditor.validator import periods as pr
from auditor.validator import sharpe as sh
from auditor.validator import validate, validate_returns

PHI = NormalDist().cdf


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=1)


def _searched(name, **knobs):
    seed = next(s for s in range(200) if TEMPLATES[name].sample(s).params["OPTIMIZE"])
    base = TEMPLATES[name].sample(seed)
    return TemplateInstance(base.template, base.params, {**base.default_knobs, **knobs})


def _plain(name):
    seed = next(s for s in range(200) if not TEMPLATES[name].sample(s).params.get("OPTIMIZE"))
    return TEMPLATES[name].sample(seed)


# ------------------------------------------------------------------ Sharpe statistics


def test_deflated_sharpe_ratio_paper_example():
    # Bailey & Lopez de Prado (2014), numerical example: N = 100 trials, V = 1/2 (annualised),
    # SR = 2.5 annualised over 5 years of daily returns (T = 1250), skew -3, kurtosis 10,
    # 250 days a year: SR0 = 0.1132 per day and DSR = 0.9004
    sr0 = sh.expected_max_sharpe(100, 0.5 / 250)
    assert sr0 == pytest.approx(0.1132, abs=5e-5)
    dsr = sh.psr_from_moments(2.5 / math.sqrt(250), 1250, -3, 10, sr0)
    assert dsr == pytest.approx(0.9004, abs=5e-5)


def test_psr_normal_case_and_from_returns():
    sr, n = 0.05, 1000
    assert sh.psr_from_moments(sr, n) == pytest.approx(
        PHI(sr * math.sqrt(n - 1) / math.sqrt(1 + sr**2 / 2))
    )
    r = pd.Series(np.random.default_rng(0).standard_t(5, 800) * 0.01 + 0.0005)
    m = sh.moments(r)
    assert sh.probabilistic_sharpe_ratio(r) == pytest.approx(
        sh.psr_from_moments(m["sharpe"], m["n"], m["skew"], m["kurtosis"])
    )
    assert m["sharpe"] == pytest.approx(r.mean() / r.std(ddof=1))
    c = r - r.mean()
    assert m["skew"] == pytest.approx((c**3).mean() / (c**2).mean() ** 1.5)
    assert m["kurtosis"] == pytest.approx((c**4).mean() / (c**2).mean() ** 2)


def test_psr_is_calibrated_under_the_null():
    # true Sharpe 0: P(PSR > 0.95) should be about 5%
    rng = np.random.default_rng(1)
    hits = [sh.probabilistic_sharpe_ratio(rng.normal(0, 0.01, 500)) > 0.95 for _ in range(2000)]
    assert 0.035 < np.mean(hits) < 0.065


def test_expected_max_sharpe_agrees_with_the_injection_severity():
    scores = [0.3, 0.8, -0.1, 1.2, 0.5, float("nan")]  # annualised, as the grid search scores
    n, v = sh.trials_from_sharpes(scores)
    assert n == 5
    sr0 = sh.annualise(sh.expected_max_sharpe(n, v))
    assert sr0 == pytest.approx(fx.expected_max_sharpe(scores)["expected_inflation"])
    assert sh.expected_max_sharpe(1, 0.3) == 0.0


def test_min_track_record_length_reaches_the_confidence_level():
    sr, skew, kurt = 0.08, -0.5, 6.0
    n = sh.min_track_record_length(sr, skew, kurt, alpha=0.05)
    assert sh.psr_from_moments(sr, n, skew, kurt) == pytest.approx(0.95, abs=1e-9)
    assert sh.min_track_record_length(-0.01) == math.inf


# ------------------------------------------------------------------ periods


def test_max_drawdown_and_yearly_stats_known_answers():
    idx = pd.to_datetime(["2020-12-30", "2020-12-31", "2021-01-04"])
    r = pd.Series([0.1, -0.5, 0.2], index=idx)
    assert pr.max_drawdown(r) == pytest.approx(-0.5)  # 1 -> 1.1 -> 0.55
    assert pr.max_drawdown(pd.Series([-0.1], index=idx[:1])) == pytest.approx(-0.1)
    y = pr.yearly_stats(r)
    assert [x["year"] for x in y["years"]] == [2020, 2021]
    assert y["years"][0]["return"] == pytest.approx(1.1 * 0.5 - 1)
    assert y["n_years"] == 0  # both years are shorter than a month


def test_in_out_sample_matches_the_two_sample_test():
    idx = pd.bdate_range("2015-01-01", periods=600)
    r = pd.Series(np.random.default_rng(2).normal(0.0005, 0.01, 600), index=idx)
    out = pr.in_out_sample(r, "2016-01-01")
    t = fx.unpaired_sharpe_test(r[:"2015-12-31"], r["2016-01-01":])
    assert out["sharpe_in_sample"] == pytest.approx(t["flawed"])
    assert out["z"] == pytest.approx(t["z"])
    assert out["n_days_in_sample"] + out["n_days_out_of_sample"] == 600
    # the split day itself is the first out-of-sample day
    out = pr.in_out_sample(r, idx[200])
    assert out["n_days_in_sample"] == 200 and out["n_days_out_of_sample"] == 400


def test_walk_forward_chains_yearly_out_of_sample_runs(prices):
    s = _searched("rsi_reversion")
    wf = pr.walk_forward(s, prices)
    first = pd.Timestamp(s.params["SPLIT_DATE"]).year
    assert wf["first_year"] == first and wf["years"][0]["year"] == first
    for y in wf["years"]:
        r = s.run(prices, oos_start=f"{y['year']}-01-01").net_returns
        piece = wf["returns"][str(y["year"])]
        pd.testing.assert_series_equal(piece, r[str(y["year"])], check_names=False)
    # the first year uses the strategy's own split: same parameters, same returns
    as_written = fx.reported_returns(s.run(prices))
    first_year = wf["returns"][str(first)]
    pd.testing.assert_series_equal(first_year, as_written[str(first)], check_names=False)
    assert wf["n_parameter_changes"] >= 1  # the chain crosses a parameter change
    assert len(wf["returns"]) == sum(y["n_days"] for y in wf["years"])


def test_walk_forward_parameters_use_only_past_data(prices):
    s = _searched("rsi_reversion")
    wf = pr.walk_forward(s, prices)
    params = [y["params"] for y in wf["years"]]
    assert all(y["n_grid_points_scored"] > 0 for y in wf["years"])
    # sensitivity: a walk-forward that searched the whole sample would pick this every year
    full = pr._chosen(s.signal(prices, oos_start=None)[1])
    assert any(p != full for p in params)
    # each year's choice must not depend on prices from that year on: scramble them
    rng = np.random.default_rng(9)
    dates = prices.index.get_level_values("date")
    for y in wf["years"]:
        future = dates >= pd.Timestamp(f"{y['year']}-01-01")
        noisy = prices.copy()
        factor = rng.uniform(0.5, 1.5, (int(future.sum()), 1))
        noisy.loc[future, ["open", "high", "low", "close"]] *= factor
        ns = s.signal(noisy, oos_start=f"{y['year']}-01-01")[1]
        assert pr._chosen(ns) == y["params"], y["year"]


def test_walk_forward_needs_a_search(prices):
    with pytest.raises(TypeError, match="parameter search"):
        pr.walk_forward(_plain("ma_crossover"), prices)


# ------------------------------------------------------------------ factors

FRENCH_TEXT = """This file was created using the 202508 CRSP database.
The Tbill return is the simple daily rate.

,Mkt-RF,SMB,HML,RMW,CMA,RF
20200102,    0.86,   -0.97,   -0.36,    0.10,   -0.20,    0.006
20200103,   -0.67,    0.29,  -99.99,   -0.15,   -0.01,    0.006
20200106,    0.36,   -0.21,   -0.55,   -0.18,   -0.11,    0.006

 Annual Factors: January-December
,Mkt-RF,SMB,HML,RMW,CMA,RF
  2020,   23.66,   12.54,  -46.56,    2.22,  -13.62,    0.45

Copyright 2025 Eugene F. Fama and Kenneth R. French
"""


def test_parse_french_csv_reads_one_table_in_percent():
    df = ff.parse_french_csv(FRENCH_TEXT)
    assert list(df.columns) == ["mkt_rf", "smb", "hml", "rmw", "cma", "rf"]
    assert len(df) == 3 and df.index[0] == pd.Timestamp("2020-01-02")
    assert df.loc["2020-01-02", "mkt_rf"] == pytest.approx(0.86)
    assert math.isnan(df.loc["2020-01-03", "hml"])  # missing code
    mom = ff.parse_french_csv("text\n\n      ,Mom   \n20200102,   0.56\n\nCopyright\n")
    assert list(mom.columns) == ["mom"] and mom.iloc[0, 0] == pytest.approx(0.56)
    with pytest.raises(ValueError, match="header"):
        ff.parse_french_csv("no table here")


def _synthetic_factors(index, seed=0):
    rng = np.random.default_rng(seed)
    f = pd.DataFrame(rng.normal(0, 0.01, (len(index), 6)), index=index, columns=list(ff.FF5_MOM))
    f["rf"] = 0.0001
    f.attrs["version"] = "synthetic"
    return f


def test_load_factors_converts_percent(tmp_path):
    idx = pd.bdate_range("2020-01-01", periods=3)
    df = pd.DataFrame(1.0, index=pd.Index(idx, name="date"), columns=[*ff.FF5_MOM, "rf"])
    df.to_csv(tmp_path / "ff_factors_daily.csv")
    out = ff.load_factors(tmp_path / "ff_factors_daily.csv")
    assert (out.to_numpy() == 0.01).all() and "2020-01-03" in out.attrs["version"]
    with pytest.raises(FileNotFoundError, match="download_ff_factors"):
        ff.load_factors(tmp_path / "missing.csv")


def test_factor_regression_recovers_known_loadings():
    idx = pd.bdate_range("2010-01-01", periods=2000)
    f = _synthetic_factors(idx)
    beta = np.array([1.2, 0.3, -0.4, 0.0, 0.2, 0.5])
    noise = np.random.default_rng(1).normal(0, 0.002, len(idx))
    alpha = 0.0002
    r = pd.Series(alpha + f[list(ff.FF5_MOM)].to_numpy() @ beta + f["rf"] + noise, index=idx)
    out = ff.factor_regression(r, f)
    assert out["alpha_daily"] == pytest.approx(alpha, abs=1e-4)
    assert out["alpha_annual"] == pytest.approx(252 * out["alpha_daily"])
    for name, b in zip(ff.FF5_MOM, beta, strict=True):
        assert out["betas"][name]["beta"] == pytest.approx(b, abs=0.02)
    assert out["r2"] > 0.9 and out["newey_west_lag"] == ff.newey_west_lag(2000)
    json.dumps(out, allow_nan=False)


def test_newey_west_known_answers():
    rng = np.random.default_rng(3)
    n = 300
    x = np.column_stack([np.ones(n), rng.normal(size=n)])
    y = x @ [0.1, 0.5] + rng.normal(size=n)
    fit = ff.ols_newey_west(y, x, 0)
    b = np.linalg.lstsq(x, y, rcond=None)[0]
    e = y - x @ b
    inv = np.linalg.inv(x.T @ x)
    hc0 = inv @ (x.T * e**2) @ x @ inv  # White (1980)
    np.testing.assert_allclose(fit["beta"], b)
    np.testing.assert_allclose(fit["cov"], hc0)
    # lag 1 by hand: S = sum u_t u_t' + 1/2 * sum (u_t u_{t-1}' + u_{t-1} u_t')
    u = x * e[:, None]
    s = u.T @ u + 0.5 * (u[1:].T @ u[:-1] + u[:-1].T @ u[1:])
    np.testing.assert_allclose(ff.ols_newey_west(y, x, 1)["cov"], inv @ s @ inv)
    assert ff.newey_west_lag(100) == 4 and ff.newey_west_lag(2500) == 8


def test_newey_west_matches_statsmodels():
    sm = pytest.importorskip("statsmodels.api")
    rng = np.random.default_rng(4)
    x = np.column_stack([np.ones(500), rng.normal(size=(500, 2))])
    y = x @ [0.0, 1.0, -2.0] + np.convolve(rng.normal(size=504), np.ones(5), "valid")
    ref = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": 6, "use_correction": False})
    np.testing.assert_allclose(ff.ols_newey_west(y, x, 6)["se"], ref.bse, rtol=1e-10)


def test_excess_return_uses_net_exposure():
    idx = pd.bdate_range("2020-01-01", periods=3)
    r, rf = pd.Series(0.01, index=idx), pd.Series(0.001, index=idx)
    neutral = pd.DataFrame({"A": 1.0, "B": -1.0}, index=idx)
    invested = pd.DataFrame({"A": 0.6, "B": 0.4}, index=idx)
    assert (ff.excess_returns(r, rf, neutral)[0] == 0.01).all()
    # end-of-day positions: the first day is not yet invested
    assert ff.excess_returns(r, rf, invested)[0].to_numpy() == pytest.approx([0.01, 0.009, 0.009])
    assert ff.excess_returns(r, rf)[1] == "minus rf"
    # day by day: exposure and rate both change; weights are end-of-day positions, so day
    # t is exposed to row t - 1 (nothing before the first row)
    idx = pd.bdate_range("2020-01-01", periods=4)
    r = pd.Series([0.01, 0.02, -0.01, 0.0], index=idx)
    rf = pd.Series([0.001, 0.002, 0.003, 0.004], index=idx)
    w = pd.DataFrame({"A": [1.0, 0.5, -0.5], "B": [0.0, 0.5, 2.0]}, index=idx[:3])
    got = ff.excess_returns(r, rf, w)[0].to_numpy()
    assert got == pytest.approx([0.01, 0.02 - 1.0 * 0.002, -0.01 - 1.0 * 0.003,
                                 0.0 - 1.5 * 0.004])  # fmt: skip


def test_factor_regression_refuses_stale_factor_data():
    idx = pd.bdate_range("2010-01-01", periods=1000)
    f = _synthetic_factors(idx[:900])
    r = pd.Series(np.random.default_rng(5).normal(0, 0.01, 1000), index=idx)
    with pytest.raises(ValueError, match="update the factor file"):
        ff.factor_regression(r, f)


# ------------------------------------------------------------------ end to end


def test_validate_searched_strategy(prices):
    s = _searched("ma_crossover")
    dates = prices.index.get_level_values("date").unique()
    out = validate(s, prices, factors=_synthetic_factors(dates))
    json.dumps(out, allow_nan=False)
    r = fx.reported_returns(s.run(prices))
    assert out["report_start"] == s.params["SPLIT_DATE"]
    assert out["sharpe"]["sharpe_annual"] == pytest.approx(fx.annual_sharpe(r))
    assert out["sharpe"]["psr_vs_zero"] == pytest.approx(sh.probabilistic_sharpe_ratio(r))
    scores = list(s.signal(prices)[1]["scores"].values())
    n, v = sh.trials_from_sharpes(scores)
    dsr = sh.deflated_sharpe_ratio(r, n, v)["dsr"]
    # an honest out-of-sample report: the DSR is only a conservative bound, named as such
    assert out["deflated_sharpe"]["dsr_conservative"] == pytest.approx(dsr)
    assert "dsr" not in out["deflated_sharpe"]
    assert out["deflated_sharpe"]["reported_period_searched"] is False
    assert out["in_out_sample"]["split"] == s.params["SPLIT_DATE"]
    # in sample starts on the first day a position is held, not on the warm-up days
    run = s.run(prices)
    active = (run.weights.abs().sum(axis=1) > 0).shift(1, fill_value=False)
    first = active.idxmax()
    assert first > run.net_returns.index[0]
    n_in = int(((run.net_returns.index >= first) & (run.net_returns.index < r.index[0])).sum())
    assert out["in_out_sample"]["n_days_in_sample"] == n_in
    assert "error" not in out["walk_forward"] and "error" not in out["factors"]
    assert out["factors"]["n_days"] == len(r)
    assert [x["size"] for x in out["capacity"]["sizes"]] == [1e5, 1e6, 1e7]


def test_validate_flags_in_sample_reporting_and_handles_other_templates(prices):
    flawed = validate(_searched("momentum", oos_start=None), prices, factors=False)
    assert flawed["deflated_sharpe"]["reported_period_searched"] is True
    assert "dsr" in flawed["deflated_sharpe"]  # the paper's case: searched days are reported
    assert "in_out_sample" not in flawed  # the report starts on the first day
    s = TEMPLATES["ml_logistic"].sample(0)
    ml = validate(s, prices, factors=False)
    assert "walk_forward" not in ml and "deflated_sharpe" not in ml
    # the ML templates hold nothing during training: no in-sample record to compare with
    run = s.run(prices)
    assert (
        (run.weights.loc[: pd.Timestamp(ml["report_start"]) - pd.Timedelta(days=1)] == 0)
        .all()
        .all()
    )
    assert "in_out_sample" not in ml
    plain = validate(_plain("rsi_reversion"), prices, factors=False)
    assert set(plain) >= {"sharpe", "yearly", "capacity"} and "deflated_sharpe" not in plain
    assert plain["factors"] == {"skipped": "factor regression switched off"}


def test_validate_returns_for_a_bare_series():
    idx = pd.bdate_range("2012-01-02", periods=1500)
    r = pd.Series(np.random.default_rng(6).normal(0.0004, 0.01, 1500), index=idx)
    out = validate_returns(r, trial_sharpes=[0.2, 0.9, 0.4], split="2015-01-01",
                           factors=_synthetic_factors(idx))  # fmt: skip
    json.dumps(out, allow_nan=False)
    assert out["deflated_sharpe"]["n_trials"] == 3
    assert out["in_out_sample"]["split"] == "2015-01-01"
    assert out["factors"]["excess_return"] == "minus rf"
    bad = validate_returns(pd.Series(0.0, index=idx), factors=False)
    assert "error" in bad["sharpe"]  # zero variance is reported, not raised


def test_validate_returns_checks_its_input(monkeypatch):
    idx = pd.bdate_range("2012-01-02", periods=600)
    r = pd.Series(np.random.default_rng(7).normal(0.0004, 0.01, 600), index=idx)
    lead = r.copy()
    lead.iloc[0] = np.nan  # as from pct_change: dropped
    out = validate_returns(lead, factors=False)
    assert out["start"] == str(idx[1].date()) and out["sharpe"]["n_days"] == 599
    gap = r.copy()
    gap.iloc[300] = np.nan
    with pytest.raises(ValueError, match="after the first valid value"):
        validate_returns(gap, factors=False)
    with pytest.raises(ValueError, match="DatetimeIndex"):
        validate_returns(pd.Series(r.to_numpy()), factors=False)

    def broken(*args, **kwargs):
        raise ValueError("factor file lacks ['mom']")

    monkeypatch.setattr(ff, "load_factors", broken)
    assert "error" in validate_returns(r)["factors"]  # reported, not raised


@pytest.mark.skipif(not ff.FACTORS_PATH.exists(), reason="factor file not downloaded")
def test_committed_factor_file_is_well_formed():
    f = ff.load_factors()
    manifest = json.loads(ff.MANIFEST_PATH.read_text())
    assert list(f.columns) == [*ff.FF5_MOM, "rf"]
    assert f.index.is_monotonic_increasing and not f.index.has_duplicates
    assert not f.isna().any().any() and len(f) == manifest["n_rows"]
    assert str(f.index[0].date()) == manifest["first_date"]
    assert str(f.index[-1].date()) == manifest["last_date"]
    # decimals, not percent: daily factor returns are a few percent at most
    assert f[list(ff.FF5_MOM)].abs().max().max() < 0.25
    assert (f["rf"] >= 0).all() and f["rf"].max() < 0.001
    assert f.index.dayofweek.max() <= 4  # trading days only
    assert f.loc["1987-10-19", "mkt_rf"] < -0.15  # Black Monday
