"""Cost model: spread estimators (point-in-time, known answers), cost names, range, severity."""

import math

import numpy as np
import pandas as pd
import pytest

import auditor.costs.spreads as spreads
from auditor.costs import (
    cost_model_name,
    cost_severity,
    fees,
    flat_cost_model,
    flat_cost_per_side,
    half_spread,
    parse_cost_model,
    traded_cost_bps,
)
from auditor.costs.intraday import daily_edge, regular_session
from auditor.data import synthetic_prices
from auditor.templates import TEMPLATES
from auditor.types import BacktestResult
from auditor.universe import UNIVERSE_PATH, load_universe_prices

RNG = np.random.default_rng(42)


def simulate_minute_bars(spread, days=60, trades_per_min=30, daily_vol=0.012, seed=0):
    """Efficient price random walk; every trade at mid*(1 +/- spread/2); 1-minute bars
    stamped in UTC for a New York regular session (plus pre/post-market bars to drop)."""
    rng = np.random.default_rng(seed)
    frames = []
    for d in pd.bdate_range("2021-03-01", periods=days):
        n = trades_per_min * 390
        eff = np.cumsum(rng.normal(0, daily_vol / np.sqrt(n), n))
        px = (100 * np.exp(eff) * (1 + rng.choice([-1.0, 1.0], n) * spread / 2)).reshape(390, -1)
        start = pd.Timestamp(f"{d.date()} 09:30", tz="America/New_York")
        idx = pd.date_range(start, periods=390, freq="1min").tz_convert("UTC")
        frames.append(
            pd.DataFrame(
                {"open": px[:, 0], "high": px.max(1), "low": px.min(1), "close": px[:, -1]},
                index=idx,
            )
        )
        # a pre-market bar with a wild price must be ignored
        frames.append(
            pd.DataFrame(
                {"open": 1.0, "high": 500.0, "low": 0.5, "close": 1.0},
                index=[(start - pd.Timedelta(minutes=30)).tz_convert("UTC")],
            )
        )
    return pd.concat(frames).sort_index()


# ----------------------------------------------------------------------------- intraday EDGE


@pytest.mark.parametrize("spread_bps", [2, 5, 20])
def test_minute_bar_edge_recovers_tiny_spreads(spread_bps):
    est = daily_edge(simulate_minute_bars(spread_bps / 1e4, seed=spread_bps))
    assert len(est) == 60 and (est["n_bars"] == 390).all()
    # within 0.35 bp or 5% (a slight upward bias at larger spreads, ~3% at 20 bps)
    tol = max(0.35, 0.05 * spread_bps)
    assert 1e4 * est["edge_1m"].median() == pytest.approx(spread_bps, abs=tol)


def test_regular_session_handles_daylight_saving():
    # 13:30 UTC is 09:30 in summer (EDT) but 08:30 in winter (EST)
    idx = pd.DatetimeIndex(["2021-07-01 13:30", "2021-01-04 13:30", "2021-01-04 14:30"], tz="UTC")
    bars = pd.DataFrame({"open": 1.0, "high": 1.0, "low": 1.0, "close": 1.0}, index=idx)
    kept = regular_session(bars)
    assert len(kept) == 2  # July 13:30 UTC and January 14:30 UTC


def test_too_few_bars_gives_no_estimate():
    bars = simulate_minute_bars(5e-4, days=1).iloc[:20]
    assert daily_edge(bars)["edge_1m"].isna().all()


# ----------------------------------------------------------------------------- daily estimators


@pytest.fixture(scope="module")
def px():
    return synthetic_prices(("AAA", "BBB"), n_days=400, seed=3)


@pytest.mark.parametrize("estimator", ["edge", "corwin_schultz", "vov"])
def test_estimates_do_not_depend_on_future_prices(px, estimator):
    full = half_spread(px, estimator, 21)
    dates = full.index
    for cut in (dates[60], dates[200], dates[-50]):
        part = half_spread(px.loc[:cut], estimator, 21)
        pd.testing.assert_frame_equal(part, full.loc[:cut], check_freq=False)


@pytest.mark.parametrize("estimator", ["edge", "corwin_schultz", "vov"])
def test_value_on_day_t_ignores_day_t(px, estimator):
    t = px.index.get_level_values("date").unique()[150]
    bumped = px.copy()
    bumped.loc[(t, "AAA"), ["high", "volume"]] *= [1.05, 10]
    a, b = half_spread(px, estimator, 21), half_spread(bumped, estimator, 21)
    assert a.loc[t, "AAA"] == b.loc[t, "AAA"]
    assert a.loc[:, "AAA"].shift(-1).loc[t] != b.loc[:, "AAA"].shift(-1).loc[t]


def test_negatives_are_floored_and_counted(px):
    hs = half_spread(px, "edge", 21)  # synthetic prices have no spread: many negatives
    assert (hs.dropna() >= 0).all().all()
    assert sum(hs.attrs["floored_negative"].values()) > 0
    assert hs.attrs["lag"] == 1


def test_vov_formula_hand_computed():
    idx = pd.MultiIndex.from_product(
        [pd.bdate_range("2020-01-01", periods=4), ["X"]], names=["date", "ticker"]
    )
    close = np.array([100.0, 101.0, 99.99, 100.9899])
    p = pd.DataFrame(
        {"open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1e6},
        index=idx,
    )
    hs = half_spread(p, "vov", 3)
    r = np.array([0.01, -0.01, 0.01])
    dv = (close[1:] * 1e6).mean()
    expected_full = 8.0 * r.std(ddof=1) ** (2 / 3) / dv ** (1 / 3)
    # window 3 needs 3 returns (days 1..3); lagged one bar -> no value yet on day 3
    assert hs["X"].isna().all()
    hs4 = spreads.vov_spread(p.droplevel("ticker"), 3)
    assert hs4.iloc[-1] == pytest.approx(expected_full, rel=1e-9)


def test_edge_1m_is_read_from_cache_and_lagged(tmp_path, monkeypatch, px):
    dates = px.index.get_level_values("date").unique()
    daily = pd.DataFrame({"edge_1m": 0.0004, "n_bars": 390}, index=dates[100:])
    daily.to_parquet(tmp_path / "AAA.parquet")
    monkeypatch.setattr(spreads, "EDGE_1M_DIR", tmp_path)
    hs = half_spread(px, "edge_1m", 21)
    assert hs.attrs["missing_intraday"] == ["BBB"]
    first = hs["AAA"].first_valid_index()
    assert first > dates[100]  # needs half a window of days, then the one-bar lag
    assert hs["AAA"].dropna().iloc[-1] == pytest.approx(0.0002)  # half of a 4 bps spread


def test_daily_edge_is_accurate_only_for_larger_spreads():
    """Documents why we moved off daily bars: fine at 50 bps, useless near 1 bp."""
    rng = np.random.default_rng(1)
    out = {}
    for s in (1e-4, 50e-4):
        n_days, steps = 600, 390
        eff = np.cumsum(rng.normal(0, 0.01 / np.sqrt(steps), n_days * steps)).reshape(n_days, steps)
        prices_ = 100 * np.exp(eff) * (1 + rng.choice([-1.0, 1.0], eff.shape) * s / 2)
        idx = pd.MultiIndex.from_product(
            [pd.bdate_range("2010-01-04", periods=n_days), ["S"]], names=["date", "ticker"]
        )
        p = pd.DataFrame(
            {"open": prices_[:, 0], "high": prices_.max(1), "low": prices_.min(1),
             "close": prices_[:, -1], "volume": 1e6},
            index=idx,
        )  # fmt: skip
        out[s] = 2 * half_spread(p, "edge", 63)["S"].mean()
    assert out[50e-4] == pytest.approx(50e-4, rel=0.1)
    assert out[1e-4] > 2.5e-4  # >2.5x the true 1 bp: daily data cannot resolve it


# ---------------------------------------------------------------- names, range, severity


@pytest.mark.parametrize(
    "name",
    [
        "none",
        "flat-5bps",
        "EDGE1M-21d-lag1",
        "VOV-63d-lag1",
        "EDGE-21d-lag1 + fees-v2026.10",
        "SPREAD-v1 + fees-v2026.10",
    ],
)
def test_cost_model_names_round_trip(name):
    cm = parse_cost_model(name)
    if cm.estimator is not None:
        assert cost_model_name(cm.estimator, cm.window, cm.fee_table) == name
    elif cm.flat_bps is not None:
        assert flat_cost_model(cm.flat_bps) == name
    else:
        assert name in ("none", "SPREAD-v1 + fees-v2026.10")


@pytest.mark.parametrize("bps", [0, 2.5, 5, 1e-5, 12.25])
def test_flat_cost_names_parse_back(bps):
    assert flat_cost_per_side(flat_cost_model(bps)) == pytest.approx(bps / 1e4)


def test_two_fee_tables_are_refused():
    with pytest.raises(ValueError, match="two fee tables"):
        parse_cost_model("flat-5bps + fees-v2026.10 + fees-v2026.10")


def test_bad_cost_model_names():
    for bad in ("flat-5", "EDGE-21d", "VOV-63d-lag1 + flat-2bps", "fees-2026"):
        with pytest.raises(ValueError):
            parse_cost_model(bad)
    with pytest.raises(ValueError, match="not a flat"):
        flat_cost_per_side("VOV-63d-lag1")
    with pytest.raises(ValueError, match="unknown fee table"):
        fees(pd.DataFrame({"date": [], "traded_value": [], "price": []}), "fees-v1999.01")


def test_traded_cost_is_value_weighted():
    d = pd.bdate_range("2024-01-01", periods=2)
    r = BacktestResult(
        gross_returns=pd.Series([0.0, 0.0], index=d),
        net_returns=pd.Series([0.0, 0.0], index=d),
        weights=pd.DataFrame({"A": 0.0, "B": 0.0}, index=d),
        trades=pd.DataFrame(
            {"date": [d[0], d[1]], "ticker": ["A", "B"], "traded_value": [300.0, -100.0]}
        ),
        equity=pd.Series([1.0, 1.0], index=d),
        meta={"initial_capital": 1.0},
    )
    per_side = pd.DataFrame({"A": [0.0001, 0.0009], "B": [0.0009, 0.0005]}, index=d)
    # (300 * 1 bp + 100 * 5 bps) / 400 = 2 bps
    assert traded_cost_bps(r, per_side) == pytest.approx(2.0)
    with pytest.raises(ValueError, match="no cost estimate"):
        traded_cost_bps(r, per_side.where(per_side > 0.0006))


@pytest.mark.parametrize(
    "be, expected",
    [(1.0, "high"), (2.0, "medium"), (5.0, "medium"), (5.1, "low"), (-3, "low"), (0.0, "low")],
)
def test_severity_rule(be, expected):
    assert cost_severity(be, 2.0, 5.0) == expected


def test_severity_edge_cases():
    assert cost_severity(float("nan"), 2.0, 5.0) == "low"
    with pytest.raises(ValueError):
        cost_severity(1.0, 5.0, 2.0)


def test_templates_run_with_a_spread_cost_model():
    prices = synthetic_prices(("SPY", "QQQ", "AAA"), n_days=900, start="2014-01-01", seed=5)
    inst = TEMPLATES["ma_crossover"].sample(0)
    inst.params.update(TICKER="SPY", START="2015-01-01", END="2017-06-30")
    r = inst.run(prices, cost_model="VOV-63d-lag1")
    assert r.meta["cost_model"] == "VOV-63d-lag1"
    assert (r.net_returns <= r.gross_returns + 1e-15).all()
    assert (r.gross_returns - r.net_returns).sum() > 0
    assert "cost_per_side(COST_MODEL, prices)" in inst.render(cost_model="VOV-63d-lag1").text


# ----------------------------------------------------------------------------- real data


@pytest.mark.skipif(not UNIVERSE_PATH.exists(), reason="run scripts/download_prices.py first")
def test_real_data_levels():
    real = load_universe_prices()
    spy = real[real.index.get_level_values("ticker") == "SPY"]
    vov = 2e4 * half_spread(spy, "vov", 63)["SPY"].loc["2016":"2024"].median()
    daily_edge_bps = 2e4 * half_spread(spy, "edge", 21)["SPY"].loc["2016":"2024"].median()
    assert 0.2 < vov < 5.0, vov  # SPY's true spread is under 1 bp
    assert daily_edge_bps > 10.0  # the documented daily-bar bias
    assert not math.isnan(vov)


def test_spread_model_fills_new_listings_with_the_days_highest_estimate():
    from auditor.costs.model import _fill_new_listings

    idx = pd.bdate_range("2020-01-01", periods=4)
    frame = pd.DataFrame({"A": [1.0, 2.0, 3.0, 4.0], "B": [np.nan, np.nan, 5.0, 1.0],
                          "C": [np.nan, 0.5, np.nan, 2.0]}, index=idx)  # fmt: skip
    frame.iloc[0, 0] = np.nan  # a day with no estimate at all stays missing
    out = _fill_new_listings(frame)
    assert out.iloc[0].isna().all()
    assert out.loc[idx[1]].tolist() == [2.0, 2.0, 0.5]
    assert out.loc[idx[2]].tolist() == [3.0, 5.0, 5.0]
    pd.testing.assert_frame_equal(out.iloc[3:], frame.iloc[3:])
