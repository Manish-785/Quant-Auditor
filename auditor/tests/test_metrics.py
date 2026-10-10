"""Hand-computed checks of the section 6.1 metric definitions."""

import math

import numpy as np
import pandas as pd
import pytest

from auditor.metrics import (
    annual_turnover,
    break_even_bps,
    compute_metric,
    daily_turnover,
    sharpe,
    total_return,
)
from auditor.types import BacktestResult

D = pd.date_range("2024-01-02", periods=4, freq="B")


def s(values, idx=None):
    return pd.Series(values, index=(idx if idx is not None else D[: len(values)]), dtype=float)


def make_result(gross, net, trades, capital=100.0, weights=None):
    gross, net = s(gross), s(net)
    equity = capital * (1 + net).cumprod()
    if weights is None:
        weights = pd.DataFrame({"X": 0.0}, index=gross.index)
    return BacktestResult(
        gross_returns=gross,
        net_returns=net,
        weights=weights,
        trades=pd.DataFrame(trades, columns=["date", "ticker", "traded_value"]),
        equity=equity,
        meta={"initial_capital": capital},
    )


# ---------------------------------------------------------------- total return / sharpe


def test_total_return_compounds():
    assert total_return(s([0.10, -0.10])) == pytest.approx(-0.01)


def test_sharpe_hand_computed():
    # mean 0.005; sample std sqrt(5e-4 / 3) = 0.0129099...; sqrt(252)*0.005/0.0129099 = 6.14817
    assert sharpe(s([0.01, -0.01, 0.02, 0.0])) == pytest.approx(6.148170, rel=1e-6)


@pytest.mark.parametrize("values", [[0.01], [0.0, 0.0, 0.0], [0.001] * 4, [0.1] * 3])
def test_sharpe_undefined_is_nan(values):
    assert math.isnan(sharpe(s(values)))


@pytest.mark.parametrize("fn", [total_return, sharpe])
def test_nan_returns_raise(fn):
    with pytest.raises(ValueError):
        fn(s([0.01, float("nan")]))


def test_compute_metric_by_name():
    assert compute_metric("total_return", s([0.1, -0.1])) == pytest.approx(-0.01)
    with pytest.raises(ValueError):
        compute_metric("calmar", s([0.1]))


# ---------------------------------------------------------------- turnover / break-even


def test_round_trip_turnover_and_break_even():
    # Day 1: buy $100 with $100 equity, earn 1% gross -> equity 101.
    # Day 2: sell $101, earn 0. Daily turnover = [100/100, 101/101] = [1, 1] -> annual 252.
    # break_even = 1e4 * 252 * mean([0.01, 0]) / 252 = 50 bps.
    r = make_result(
        gross=[0.01, 0.0],
        net=[0.01, 0.0],
        trades=[(D[0], "X", 100.0), (D[1], "X", -101.0)],
    )
    assert daily_turnover(r).tolist() == pytest.approx([1.0, 1.0])
    assert annual_turnover(r) == pytest.approx(252.0)
    assert break_even_bps(r) == pytest.approx(50.0)


def test_same_day_trades_are_summed_and_quiet_days_count_as_zero():
    r = make_result(
        gross=[0.0, 0.0, 0.0, 0.0],
        net=[0.0, 0.0, 0.0, 0.0],
        trades=[(D[0], "X", 30.0), (D[0], "Y", -20.0)],
    )
    # (30 + 20) / 100 on day 1, zero afterwards -> mean 0.125 -> annual 31.5
    assert daily_turnover(r).tolist() == pytest.approx([0.5, 0.0, 0.0, 0.0])
    assert annual_turnover(r) == pytest.approx(31.5)


def test_break_even_nan_without_trades_and_negative_when_losing():
    assert math.isnan(break_even_bps(make_result([0.01, 0.0], [0.01, 0.0], [])))
    losing = make_result([-0.01, 0.0], [-0.01, 0.0], [(D[0], "X", 100.0), (D[1], "X", -99.0)])
    assert break_even_bps(losing) < 0


def test_break_even_zeroes_mean_net_return_exactly():
    """Charging break_even per side on every trade makes mean net return zero (weights engine)."""
    rng = np.random.default_rng(0)
    n = 60
    idx = pd.date_range("2024-01-02", periods=n, freq="B")
    w = pd.Series(rng.choice([-1.0, 0.0, 0.5, 1.0], size=n), index=idx)
    asset = pd.Series(rng.normal(0.001, 0.01, size=n), index=idx)
    gross = w * asset
    turn = w.diff().abs().fillna(w.abs())  # |delta weight|, entering from flat

    def run(cost_frac):
        net = gross - cost_frac * turn
        equity = 100.0 * (1 + net).cumprod()
        prev = equity.shift(1).fillna(100.0)
        tv = (w.diff().fillna(w) * prev)[turn > 0]
        trades = pd.DataFrame({"date": tv.index, "ticker": "X", "traded_value": tv.to_numpy()})
        return BacktestResult(
            gross, net, w.to_frame("X"), trades, equity, {"initial_capital": 100.0}
        )

    be = break_even_bps(run(0.0))
    assert math.isfinite(be) and be != 0  # sign does not matter for the identity
    assert run(be / 1e4).net_returns.mean() == pytest.approx(0.0, abs=1e-15)


# ---------------------------------------------------------------- BacktestResult contract


def test_equity_must_match_net_returns():
    with pytest.raises(ValueError, match="equity"):
        BacktestResult(
            s([0.01, 0.0]),
            s([0.01, 0.0]),
            pd.DataFrame({"X": 0.0}, index=D[:2]),
            pd.DataFrame(columns=["date", "ticker", "traded_value"]),
            s([100.0, 101.0]),  # should be 101, 101
            {"initial_capital": 100.0},
        )


def test_trade_dates_must_be_on_index():
    with pytest.raises(ValueError, match="trade date"):
        make_result([0.0, 0.0], [0.0, 0.0], [(pd.Timestamp("2030-01-01"), "X", 1.0)])


def test_initial_capital_required():
    with pytest.raises(ValueError, match="initial_capital"):
        make_result([0.0], [0.0], [], capital=0.0)
