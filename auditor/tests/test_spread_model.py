"""Spread model v1 (point estimate + range), its calibration, and the cost sensitivity check."""

import json

import numpy as np
import pandas as pd
import pytest

import auditor.costs.spread_model as sm
import auditor.costs.spreads as spreads
from auditor.costs import cost_per_side, parse_cost_model
from auditor.costs.sensitivity import sensitivity_row, severity_under_scaling
from auditor.data import synthetic_prices
from auditor.engine import backtest

CAL = {"vov_scale": 5.0}


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    px = synthetic_prices(("AAA", "BBB"), n_days=500, seed=4)
    dates = px.index.get_level_values("date").unique()
    rng = np.random.default_rng(0)
    edge = pd.DataFrame({"edge_1m": rng.normal(2e-4, 1e-4, 300), "n_bars": 390}, index=dates[200:])
    edge.to_parquet(tmp_path / "AAA.parquet")  # BBB has no intraday data
    monkeypatch.setattr(spreads, "EDGE_1M_DIR", tmp_path)
    return px, dates


def test_point_uses_edge_where_available_else_calibrated_vov(setup):
    px, dates = setup
    est = sm.spread_model(px, CAL)
    vov = sm.vov_spread(px.xs("AAA", level="ticker"), sm.VOV_WINDOW) / 5.0
    t = dates[150]  # before intraday data: VoV
    assert est.source.loc[t, "AAA"] == "vov"
    assert est.point.loc[t, "AAA"] == pytest.approx(vov.shift(1).loc[t])
    assert est.low.loc[t, "AAA"] == pytest.approx(est.point.loc[t, "AAA"] / 2)
    assert est.high.loc[t, "AAA"] == pytest.approx(est.point.loc[t, "AAA"] * 2)
    t = dates[400]  # intraday data: EDGE point, range spans both estimates
    assert est.source.loc[t, "AAA"] == "edge_1m"
    both = sorted([est.point.loc[t, "AAA"], vov.shift(1).loc[t]])
    assert [est.low.loc[t, "AAA"], est.high.loc[t, "AAA"]] == pytest.approx(both)
    assert set(est.source["BBB"].unique()) <= {"vov", ""}


def test_range_contains_point_and_is_nonnegative(setup):
    px, _ = setup
    est = sm.spread_model(px, CAL)
    ok = est.point.notna().to_numpy()
    lo, p, hi = (f.to_numpy(dtype=float)[ok] for f in (est.low, est.point, est.high))
    assert ok.sum() > 500
    assert (lo <= p + 1e-18).all() and (p <= hi + 1e-18).all() and (lo >= 0).all()


def test_spread_model_is_point_in_time(setup):
    px, dates = setup
    full = sm.spread_model(px, CAL)
    for cut in (dates[180], dates[230], dates[420]):
        part = sm.spread_model(px.loc[:cut], CAL)
        for a, b in zip(
            (part.point, part.low, part.high), (full.point, full.low, full.high), strict=True
        ):
            pd.testing.assert_frame_equal(a, b.loc[:cut], check_freq=False)


def test_fit_vov_scale_and_out_of_time_report():
    days = pd.bdate_range("2016-01-01", "2021-12-31")
    edge = {t: pd.Series(1e-4 * (i + 1), index=days) for i, t in enumerate("ABCDEFGHIJKL")}
    vov = pd.DataFrame({t: 5 * e for t, e in edge.items()})
    cal = sm.fit_vov_scale(edge, vov)
    assert cal["vov_scale"] == pytest.approx(5.0)
    assert cal["out_of_time"]["median_ratio"] == pytest.approx(1.0)
    assert cal["out_of_time"]["share_within_2x"] == 1.0
    assert cal["n_fit_ticker_years"] == 36


def test_calibration_file_is_required(tmp_path, monkeypatch):
    monkeypatch.setattr(sm, "CALIBRATION_PATH", tmp_path / "missing.json")
    with pytest.raises(FileNotFoundError, match="calibrate_spread_model"):
        sm.load_calibration()
    (tmp_path / "ok.json").write_text(json.dumps(CAL))
    assert sm.load_calibration(tmp_path / "ok.json")["vov_scale"] == 5.0


def test_vov_uses_traded_dollar_volume():
    """Dividend-adjusted close understates old dollar volume; adj_factor undoes it."""
    px = synthetic_prices(("AAA",), n_days=100, seed=1).droplevel("ticker")
    with_factor = px.assign(adj_factor=0.5)  # traded price = 2x the adjusted close
    a, b = spreads.vov_spread(px, 21), spreads.vov_spread(with_factor, 21)
    np.testing.assert_allclose(b.dropna(), a.dropna() * 2 ** (-1 / 3))


def test_spread_model_cost_name(setup, tmp_path, monkeypatch):
    px, _ = setup
    (tmp_path / "cal.json").write_text(json.dumps(CAL))
    monkeypatch.setattr(sm, "CALIBRATION_PATH", tmp_path / "cal.json")
    assert parse_cost_model("SPREAD-v1").spread_model == "SPREAD-v1"
    assert parse_cost_model("SPREAD-v1 + fees-v2026.10").fee_table == "fees-v2026.10"
    with pytest.raises(ValueError):
        parse_cost_model("SPREAD-v1 + flat-2bps")
    per_side = cost_per_side("SPREAD-v1", px)
    pd.testing.assert_frame_equal(per_side, sm.spread_model(px, CAL).point / 2)


@pytest.mark.parametrize(
    "be, expected",
    [
        (10.0, {0.5: "low", 1.0: "low", 2.0: "low"}),  # far above the range
        (2.5, {0.5: "low", 1.0: "medium", 2.0: "high"}),  # inside it: label depends on scale
        (0.5, {0.5: "high", 1.0: "high", 2.0: "high"}),
    ],
)
def test_severity_under_scaling(be, expected):
    assert severity_under_scaling(be, 2.0, 3.0) == expected


def test_fees_are_added_unscaled():
    # spread [1, 2] x0.5 = [0.5, 1] + fees 1 = [1.5, 2]: break-even 1.8 is "medium"
    assert severity_under_scaling(1.8, 1.0, 2.0, fixed=1.0)[0.5] == "medium"


def test_sensitivity_row(setup, monkeypatch):
    px, dates = setup
    w = pd.DataFrame({"AAA": np.tile([1.0, 0.0], len(dates) // 2)}, index=dates)
    r = backtest(w, px, fill="next_open")
    monkeypatch.setattr(
        "auditor.costs.sensitivity.spread_model_range_bps", lambda *a, **k: (1.0, 1.5, 2.0)
    )
    row = sensitivity_row(r, px)
    assert row["spread_low_bps"] == 1.0 and row["spread_high_bps"] == 2.0
    assert row["fee_bps"] > 0
    assert set(row) >= {"break_even_bps", "severity_x0.5", "severity_x1", "severity_x2", "flips"}


# ----------------------------------------------------------------------------- review fixes


def test_cost_cache_sees_any_change_in_prices(setup, tmp_path, monkeypatch):
    px, _ = setup
    (tmp_path / "cal.json").write_text(json.dumps(CAL))
    monkeypatch.setattr(sm, "CALIBRATION_PATH", tmp_path / "cal.json")
    a = cost_per_side("SPREAD-v1", px)
    b = cost_per_side("SPREAD-v1", px.assign(volume=px["volume"] * 100))  # only volume changes
    assert not a.equals(b)
    assert (b.loc[:, "BBB"].dropna() < a.loc[:, "BBB"].dropna()).all()  # more volume, cheaper


def test_one_zero_volume_day_does_not_blank_vov():
    px = synthetic_prices(("AAA",), n_days=300, seed=2).droplevel("ticker")
    v0 = spreads.vov_spread(px, 63)
    bad = px.copy()
    bad.iloc[150, bad.columns.get_loc("volume")] = 0.0
    v1 = spreads.vov_spread(bad, 63)
    assert v1.iloc[64:].isna().sum() == 0
    assert v0.iloc[:50].isna().all()  # warm-up: 80% of the 63-day window


def test_early_close_days_get_no_intraday_estimate(tmp_path, monkeypatch):
    from auditor.costs.intraday import daily_edge, early_close_dates

    assert pd.Timestamp("2016-11-25") in early_close_dates()
    day = pd.Timestamp("2016-11-25 09:30", tz="America/New_York")
    idx = pd.date_range(day, periods=390, freq="1min").tz_convert("UTC")
    rng = np.random.default_rng(0)
    p = 100 + np.cumsum(rng.normal(0, 0.01, 390))
    bars = pd.DataFrame({"open": p, "high": p + 0.01, "low": p - 0.01, "close": p}, index=idx)
    assert daily_edge(bars)["edge_1m"].isna().all()
    # files downloaded before the fix are ignored on those days at read time
    # (the half-day is a stale value; window 3 needs all 3 days, so a kept half-day would
    # give 2016-11-25 an estimate)
    dates = pd.bdate_range("2016-11-01", "2016-12-30")
    edge = pd.Series(1e-4, index=dates).where(dates != pd.Timestamp("2016-11-25"), 0.05)
    pd.DataFrame({"edge_1m": edge, "n_bars": 390}).to_parquet(tmp_path / "X.parquet")
    s = spreads.edge_1m_spread("X", dates, 3, tmp_path)
    raw = pd.read_parquet(tmp_path / "X.parquet")["edge_1m"]
    assert raw.loc["2016-11-25"] == 0.05
    assert np.isnan(s.loc["2016-11-25"]) and s.max() == pytest.approx(1e-4)
    assert s.notna().sum() > 30  # the rest is still used
