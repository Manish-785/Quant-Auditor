"""Known-answer tests for the backtest engine (fill timing, drift, costs, no look-ahead)."""

import numpy as np
import pandas as pd
import pytest

from auditor.data import synthetic_prices
from auditor.engine import backtest
from auditor.metrics import break_even_bps, daily_turnover

D = pd.bdate_range("2024-01-01", periods=5)
#             day:   0      1      2     3      4
CLOSE = np.array([100.0, 110.0, 99.0, 99.0, 108.9])
OPEN = np.array([100.0, 105.0, 100.0, 99.0, 100.0])


def one_asset():
    idx = pd.MultiIndex.from_product([D, ["X"]], names=["date", "ticker"])
    return pd.DataFrame(
        {
            "open": OPEN,
            "high": np.maximum(OPEN, CLOSE) + 1,
            "low": np.minimum(OPEN, CLOSE) - 1,
            "close": CLOSE,
            "volume": 1e6,
        },
        index=idx,
    )


def target(rows: dict) -> pd.DataFrame:
    """Rows {day: weight}; days not listed are 'no rebalance'."""
    return pd.DataFrame({"X": [rows.get(i, np.nan) for i in range(len(D))]}, index=D)


BUY_DAY0 = target({0: 1.0})


# ------------------------------------------------------------------ fill timing


def test_same_close_holds_from_signal_close():
    r = backtest(BUY_DAY0, one_asset(), fill="same_close", initial_capital=100.0)
    assert r.equity.tolist() == pytest.approx(CLOSE.tolist())  # equity tracks the close
    assert r.trades[["traded_value", "shares", "price"]].iloc[0].tolist() == [100.0, 1.0, 100.0]
    assert r.trades["date"].iloc[0] == D[0]


def test_next_close_fills_one_bar_later():
    r = backtest(BUY_DAY0, one_asset(), fill="next_close", initial_capital=100.0)
    # bought at close of day 1 (110): equity 100, 100, 90, 90, 99
    assert r.equity.tolist() == pytest.approx([100.0, 100.0, 90.0, 90.0, 99.0])
    assert r.trades["date"].iloc[0] == D[1] and r.trades["price"].iloc[0] == 110.0


def test_next_open_fills_at_next_open():
    r = backtest(BUY_DAY0, one_asset(), fill="next_open", initial_capital=100.0)
    # bought at open of day 1 (105): equity = 100 * close / 105 from day 1 on
    expected = [100.0, *(100.0 * CLOSE[1:] / 105.0)]
    assert r.equity.tolist() == pytest.approx(expected)
    assert r.trades["price"].iloc[0] == 105.0 and r.trades["fill"].iloc[0] == "open"


def test_signal_lag_is_one_more_bar():
    lagged = backtest(BUY_DAY0, one_asset(), fill="same_close", signal_lag=1, initial_capital=100)
    nxt = backtest(BUY_DAY0, one_asset(), fill="next_close", initial_capital=100)
    pd.testing.assert_series_equal(lagged.equity, nxt.equity)


def test_exit_and_round_trip():
    tw = target({0: 1.0, 2: 0.0})
    r = backtest(tw, one_asset(), fill="same_close", initial_capital=100.0)
    # in from close 0 to close 2: 100 -> 99, then flat
    assert r.equity.tolist() == pytest.approx([100.0, 110.0, 99.0, 99.0, 99.0])
    assert r.trades["traded_value"].tolist() == pytest.approx([100.0, -99.0])


def test_short_position():
    r = backtest(target({0: -1.0}), one_asset(), fill="same_close", initial_capital=100.0)
    # day 1: -10%; day 2: weight drifted to -1.1/0.9 = -1.2222, asset -10% -> +12.22%
    assert r.net_returns.iloc[1] == pytest.approx(-0.10)
    assert r.equity.iloc[2] == pytest.approx(90.0 * (1 + (1.1 / 0.9) * 0.1))
    assert r.weights["X"].iloc[1] == pytest.approx(-1.1 / 0.9)


# ------------------------------------------------------------------ costs


def test_flat_cost_hand_computed():
    tw = target({0: 1.0, 2: 0.0})
    r = backtest(tw, one_asset(), fill="same_close", cost_per_side=0.01, initial_capital=100.0)
    # Costs come out of cash; the position stays 1 share.
    # day 0: buy 1 share for $100, pay $1 -> equity 99 (share 100, cash -1).
    # day 1: share 110 -> equity 109.  day 2: share 99 -> 98; sell $99, pay 0.99 -> 97.01.
    assert r.equity.tolist() == pytest.approx([99.0, 109.0, 97.01, 97.01, 97.01])
    assert r.gross_returns.tolist() == pytest.approx([0.0, 10 / 99, -11 / 109, 0.0, 0.0])
    assert r.trades["shares"].tolist() == pytest.approx([1.0, -1.0])  # ledger reconciles


def test_fee_hook_is_charged_in_dollars():
    tw = target({0: 1.0, 2: 0.0})
    r = backtest(
        tw, one_asset(), fill="same_close", fee_fn=lambda d: np.ones(len(d)), initial_capital=100
    )
    assert r.trades["fee"].tolist() == [1.0, 1.0]
    # 1 share bought for $100 (+$1 fee), sold for $99 (+$1 fee): 100 - 100 - 1 + 99 - 1
    assert r.equity.iloc[-1] == pytest.approx(97.0)


@pytest.mark.parametrize("fill", ["same_close", "next_open", "next_close"])
def test_net_equals_gross_minus_cost_times_turnover(fill):
    prices = synthetic_prices(("A", "B", "C", "D"), n_days=120, seed=3)
    rng = np.random.default_rng(1)
    dates = prices.index.get_level_values("date").unique()
    w = pd.DataFrame(rng.uniform(-0.5, 0.8, (len(dates), 4)), index=dates, columns=list("ABCD"))
    w.iloc[rng.random(len(dates)) < 0.6] = np.nan  # many no-rebalance days -> drift
    c = 0.0007
    free = backtest(w, prices, fill=fill)
    paid = backtest(w, prices, fill=fill, cost_per_side=c)
    expected = paid.gross_returns - c * daily_turnover(paid)
    np.testing.assert_allclose(paid.net_returns, expected, atol=1e-13)
    # paying costs from cash raises exposure by ~cost/equity, so gross returns move by about
    # (cumulative cost fraction) x (daily return): small, but not zero
    np.testing.assert_allclose(paid.gross_returns, free.gross_returns, atol=2e-4)
    # charging the break-even cost leaves (almost) zero mean net return
    be = break_even_bps(free) / 1e4
    at_be = backtest(w, prices, fill=fill, cost_per_side=abs(be))
    scale = abs(be) * daily_turnover(at_be).mean()
    assert abs(at_be.net_returns.mean() - (0.0 if be > 0 else 2 * scale)) < 0.01 * scale


@pytest.mark.parametrize("fill", ["same_close", "next_open", "next_close"])
def test_trade_ledger_reconciles_with_positions(fill):
    prices = synthetic_prices(("A", "B", "C"), n_days=150, seed=9)
    rng = np.random.default_rng(2)
    dates = prices.index.get_level_values("date").unique()
    w = pd.DataFrame(rng.uniform(-0.6, 0.9, (len(dates), 3)), index=dates, columns=list("ABC"))
    w.iloc[rng.random(len(dates)) < 0.5] = np.nan
    r = backtest(w, prices, fill=fill, cost_per_side=0.002, fee_fn=lambda d: np.full(len(d), 3.0))
    shares = r.trades.pivot_table(index="date", columns="ticker", values="shares", aggfunc="sum")
    held = shares.reindex(dates).fillna(0.0).cumsum()
    close = prices["close"].unstack()
    implied_w = held * close / r.equity.to_numpy()[:, None]
    np.testing.assert_allclose(implied_w.to_numpy(), r.weights.to_numpy(), atol=1e-9)


def test_cost_frame_nan_on_trade_day_raises():
    costs = pd.DataFrame({"X": [np.nan] * 5}, index=D)
    with pytest.raises(ValueError, match="no cost estimate"):
        backtest(BUY_DAY0, one_asset(), fill="same_close", cost_per_side=costs)


# ------------------------------------------------------------------ drift / rebalancing


def test_single_rebalance_is_buy_and_hold():
    prices = synthetic_prices(("A", "B"), n_days=60, seed=7)
    close = prices["close"].unstack()
    dates = close.index
    tw = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=dates[:1])
    r = backtest(tw, prices, fill="same_close", initial_capital=1.0)
    bh = 0.5 * close["A"] / close["A"].iloc[0] + 0.5 * close["B"] / close["B"].iloc[0]
    np.testing.assert_allclose(r.equity, bh, rtol=1e-12)
    assert len(r.trades) == 2


def test_daily_rebalance_is_constant_mix():
    prices = synthetic_prices(("A", "B"), n_days=60, seed=7)
    rets = prices["close"].unstack().pct_change().fillna(0.0)
    tw = pd.DataFrame(0.5, index=rets.index, columns=["A", "B"])
    r = backtest(tw, prices, fill="same_close", initial_capital=1.0)
    np.testing.assert_allclose(r.gross_returns, 0.5 * rets["A"] + 0.5 * rets["B"], atol=1e-14)
    assert r.meta["n_rebalances"] == 60


def test_drift_band_rebalances_a_growing_short():
    # short 1x at close 0 (100); the asset rises 10% then -10%: weights -1 -> -1.2222 ...
    r_free = backtest(target({0: -1.0}), one_asset(), fill="same_close", initial_capital=100.0)
    assert r_free.weights["X"].iloc[1] == pytest.approx(-1.1 / 0.9)
    r_band = backtest(
        target({0: -1.0}), one_asset(), fill="same_close", drift_band=0.1, initial_capital=100.0
    )
    # day 1 drift is 0.222 > 0.1 -> trade back to -1 at the close of day 1
    assert r_band.weights["X"].iloc[1] == pytest.approx(-1.0)
    assert r_band.meta["n_band_rebalances"] >= 1
    assert r_band.trades["date"].iloc[1] == D[1]
    # small drift (long 1x in one asset never drifts) triggers nothing
    r_long = backtest(BUY_DAY0, one_asset(), fill="same_close", drift_band=0.1)
    assert r_long.meta["n_band_rebalances"] == 0 and len(r_long.trades) == 1


# ------------------------------------------------------------------ no look-ahead in our own code


@pytest.mark.parametrize("fill", ["same_close", "next_open", "next_close"])
@pytest.mark.parametrize("cut", [30, 61, 99])
def test_truncation_does_not_change_the_past(fill, cut):
    """Results up to day t must not depend on prices after t (section 15, rule 1)."""
    prices = synthetic_prices(("A", "B", "C"), n_days=100, seed=11)
    dates = prices.index.get_level_values("date").unique()
    rng = np.random.default_rng(5)
    w = pd.DataFrame(rng.uniform(-1, 1, (100, 3)), index=dates, columns=list("ABC"))
    full = backtest(w, prices, fill=fill, cost_per_side=0.001)
    end = dates[cut - 1]
    part = backtest(w.loc[:end], prices.loc[:end], fill=fill, cost_per_side=0.001)
    pd.testing.assert_series_equal(part.net_returns, full.net_returns.loc[:end])
    pd.testing.assert_frame_equal(part.weights, full.weights.loc[:end])


def test_perfect_foresight_is_only_profitable_with_lookahead():
    """Canary: a signal that peeks one bar ahead looks great; the shift kills it."""
    prices = synthetic_prices(("A",), n_days=300, seed=2)
    nxt = prices["close"].unstack()["A"].pct_change().shift(-1)  # tomorrow's return (look-ahead)
    w = np.sign(nxt).fillna(0.0).to_frame("A")
    cheat = backtest(w, prices, fill="same_close")
    honest = backtest(w, prices, fill="same_close", signal_lag=1)
    assert cheat.net_returns.mean() > 0.005
    assert abs(honest.net_returns.mean()) < 0.002


# ------------------------------------------------------------------ input errors


def _err(match, tw, prices=None, **kw):
    with pytest.raises(ValueError, match=match):
        backtest(tw, one_asset() if prices is None else prices, **kw)


def test_input_errors():
    _err("partly NaN", pd.DataFrame({"X": [1.0], "Y": [np.nan]}, index=D[:1]),
         prices=synthetic_prices(("X", "Y"), n_days=5, start="2024-01-01"))  # fmt: skip
    _err(
        "not in the price calendar", pd.DataFrame({"X": [1.0]}, index=[pd.Timestamp("2024-01-06")])
    )
    _err("without prices", pd.DataFrame({"Z": [1.0]}, index=D[:1]))
    backtest(pd.DataFrame({"X": [1.0], "Z": [0.0]}, index=D[:1]), one_asset())  # zero is fine
    _err("fill must be", BUY_DAY0, fill="same_open")
    _err("signal_lag", BUY_DAY0, signal_lag=-1)
    _err("cost_per_side", BUY_DAY0, cost_per_side=-0.01)


def test_holding_through_a_missing_bar_raises():
    prices = one_asset().drop(index=(D[2], "X"))
    other = synthetic_prices(("Y",), n_days=5, start="2024-01-01")
    prices = pd.concat([prices, other]).sort_index()
    with pytest.raises(ValueError, match="has no"):
        backtest(BUY_DAY0, prices, fill="same_close")


def test_no_trades_result_is_valid():
    r = backtest(target({}), one_asset())
    assert len(r.trades) == 0 and (r.net_returns == 0).all()
