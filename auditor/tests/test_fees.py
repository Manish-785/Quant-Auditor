"""Layer 3 fees: hand-computed SEC Section 31, FINRA TAF and IBKR commissions by trade date."""

import sys
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import pytest

from auditor.costs.fees import (
    DEFAULT_FEE_TABLE,
    fee_bps,
    fee_breakdown,
    fees,
    load_fee_table,
    make_fee_fn,
    with_raw_prices,
)
from auditor.data import synthetic_prices
from auditor.templates import TEMPLATES
from auditor.types import BacktestResult


def trades(rows):
    """rows: (date, traded_value, price)"""
    return pd.DataFrame(rows, columns=["date", "traded_value", "price"]).assign(
        date=lambda d: pd.to_datetime(d["date"]), ticker="X"
    )


def test_table_is_sourced_and_ordered():
    t = load_fee_table(DEFAULT_FEE_TABLE)
    official = {"www.sec.gov", "www.finra.org", "www.interactivebrokers.com"}
    rows = t["sec_section31"]["rates"] + t["finra_taf"]["rates"] + [t["commission"]]
    for r in rows:
        assert urlparse(r["source_url"]).netloc in official, r["source_url"]
        assert r["quote"].strip()


@pytest.mark.parametrize(
    "value, price, expected",
    [
        (5_000.0, 50.0, 1.00),  # 100 shares x $0.005 = $0.50 -> $1 minimum
        (500_000.0, 50.0, 50.00),  # 10,000 shares x $0.005
        (50.0, 5.0, 0.50),  # tiny order: capped at 1% of value
        (-5_000.0, 50.0, 1.00),  # sells pay the same commission
    ],
)
def test_ibkr_fixed_commission(value, price, expected):
    out = fee_breakdown(trades([("2024-06-03", value, price)]))
    assert out["commission"].iloc[0] == pytest.approx(expected)


@pytest.mark.parametrize(
    "date, expected",
    [
        ("2005-01-06", 23.40),  # still the April 2004 rate
        ("2005-01-07", 32.90),
        ("2023-02-26", 22.90),  # day before the change
        ("2023-02-27", 8.00),
        ("2025-05-13", 27.80),
        ("2025-05-14", 0.00),  # FY2025: $0 for the rest of the year
        ("2026-04-04", 20.60),
    ],
)
def test_sec_fee_by_trade_date(date, expected):
    out = fee_breakdown(trades([(date, -1_000_000.0, 100.0)]))
    assert out["sec_fee"].iloc[0] == pytest.approx(expected)


def test_sec_fee_and_taf_only_on_sells():
    out = fee_breakdown(trades([("2024-06-03", 1_000_000.0, 100.0)]))
    assert out["sec_fee"].iloc[0] == 0 and out["taf"].iloc[0] == 0


@pytest.mark.parametrize(
    "date, shares, expected",
    [
        ("2012-06-29", 10_000, 0.95),  # $0.000095/share
        ("2012-07-02", 10_000, 1.19),
        ("2024-06-03", 10_000, 1.66),
        ("2024-06-03", 100_000, 8.30),  # capped per trade
        ("2026-10-15", 10_000, 0.00),  # FINRA fee holiday Oct-Dec 2026
    ],
)
def test_finra_taf(date, shares, expected):
    out = fee_breakdown(trades([(date, -shares * 20.0, 20.0)]))
    assert out["taf"].iloc[0] == pytest.approx(expected)


def test_trades_before_the_table_start_are_rejected():
    with pytest.raises(ValueError, match="before the (fee table|commission schedule) starts"):
        fees(trades([("2003-12-31", -1000.0, 10.0)]), DEFAULT_FEE_TABLE)


def test_trades_after_the_table_is_valid_are_rejected():
    fee_breakdown(trades([("2026-12-31", -1_000.0, 10.0)]))
    with pytest.raises(ValueError, match="newer table"):
        fee_breakdown(trades([("2027-01-04", -1_000.0, 10.0)]))


def test_per_share_fees_use_traded_not_adjusted_prices():
    """A 4:1 split later makes the adjusted price 1/4 of the price actually traded; using it
    would quadruple the share count (and the per-share commission)."""
    idx = pd.MultiIndex.from_tuples([(pd.Timestamp("2019-06-03"), "X")], names=["date", "ticker"])
    prices = pd.DataFrame({"adj_factor": [0.9], "split_factor": [4.0]}, index=idx)
    tr = trades([("2019-06-03", -90_000.0, 45.0)])  # adjusted price 45 -> traded 45/0.9*4 = 200
    raw = with_raw_prices(tr, prices)
    assert raw["raw_price"].iloc[0] == pytest.approx(200.0)
    out = fee_breakdown(raw)
    assert out["commission"].iloc[0] == pytest.approx(2.25)  # 450 shares, not 2,000
    assert out["taf"].iloc[0] == pytest.approx(450 * 0.000119)


def test_fee_bps_hand_computed():
    d = pd.bdate_range("2024-06-03", periods=2)
    prices = pd.DataFrame(
        {"adj_factor": 1.0, "split_factor": 1.0},
        index=pd.MultiIndex.from_product([d, ["X"]], names=["date", "ticker"]),
    )
    r = BacktestResult(
        gross_returns=pd.Series(0.0, index=d),
        net_returns=pd.Series(0.0, index=d),
        weights=pd.DataFrame({"X": 0.0}, index=d),
        trades=pd.DataFrame(
            {"date": d, "ticker": "X", "traded_value": [10_000.0, -10_000.0], "price": 100.0}
        ),
        equity=pd.Series(1.0, index=d),
        meta={"initial_capital": 1.0},
    )
    # buy: $1 commission; sell: $1 + SEC 27.80e-6*10,000 + TAF 100*0.000166
    total = 1.0 + 1.0 + 0.278 + 0.0166
    assert fee_bps(r, prices) == pytest.approx(1e4 * total / 20_000)


def test_engine_charges_fees_through_the_template_cost_model():
    px = synthetic_prices(("SPY", "QQQ"), n_days=1200, start="2014-01-01", seed=3)
    inst = TEMPLATES["ma_crossover"].sample(1)
    inst.params.update(TICKER="SPY", START="2015-01-01", END="2018-06-30")
    flat = inst.run(px, cost_model="flat-2bps")
    with_fees = inst.run(px, cost_model="flat-2bps + fees-v2026.10")
    assert "fee" in with_fees.trades.columns
    # each order pays at least the $1 minimum or 1% of its value (the cap), whichever is less
    floor = np.minimum(1.0, 0.01 * with_fees.trades["traded_value"].abs())
    assert (with_fees.trades["fee"] >= floor - 1e-12).all()
    assert with_fees.equity.iloc[-1] < flat.equity.iloc[-1]
    np.testing.assert_allclose(
        with_fees.trades["fee"],
        fees(with_raw_prices(with_fees.trades, px), DEFAULT_FEE_TABLE),
    )


def test_fee_fn_requires_adjustment_factors():
    px = synthetic_prices(("A",), n_days=20).drop(columns=["split_factor"])
    with pytest.raises(ValueError, match="split_factor"):
        make_fee_fn(DEFAULT_FEE_TABLE, px)


def test_commission_schedule_start_is_enforced():
    # SEC and TAF rows exist for 2004-12, but the commission schedule is applied from 2005
    with pytest.raises(ValueError, match="commission schedule starts"):
        fees(trades([("2004-12-01", -1000.0, 10.0)]), DEFAULT_FEE_TABLE)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_non_finite_trade_value_is_rejected_not_charged_zero(value):
    with pytest.raises(ValueError, match="traded_value"):
        fees(trades([("2024-06-03", value, 10.0)]), DEFAULT_FEE_TABLE)


def test_missing_trade_date_is_rejected_not_given_the_newest_rate():
    tr = trades([("2024-06-03", -1e6, 10.0)])
    tr.loc[0, "date"] = pd.NaT
    with pytest.raises(ValueError, match="missing date"):
        fees(tr, DEFAULT_FEE_TABLE)


def test_negative_integer_rate_is_rejected(tmp_path, monkeypatch):
    import json

    table = load_fee_table(DEFAULT_FEE_TABLE)
    bad = json.loads(json.dumps(table))
    bad["version"] = "fees-vtest"
    bad["finra_taf"]["rates"][0]["max_per_trade"] = -1  # an int, not a float
    (tmp_path / "fees-vtest.json").write_text(json.dumps(bad))
    # auditor.costs re-exports a function named fees, which shadows the module attribute
    monkeypatch.setattr(sys.modules["auditor.costs.fees"], "FEES_DIR", tmp_path)
    load_fee_table.cache_clear()
    try:
        with pytest.raises(ValueError, match="negative"):
            load_fee_table("fees-vtest")
    finally:
        load_fee_table.cache_clear()
