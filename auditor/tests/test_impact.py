"""Cost model Layer 4 (market impact as a capacity statement): hand computations, the
square-root scaling and point-in-time inputs."""

import math

import numpy as np
import pandas as pd
import pytest

from auditor.costs import impact as im
from auditor.data import synthetic_prices
from auditor.engine import backtest
from auditor.types import BacktestResult


@pytest.fixture(scope="module")
def prices():
    return synthetic_prices(("AAA", "BBB"), n_days=400, start="2018-01-02", seed=4)


def _run(prices, weights, capital=100_000.0):
    dates = prices.index.get_level_values("date").unique()
    target = pd.DataFrame(np.nan, index=dates, columns=["AAA", "BBB"])
    for day, w in weights.items():
        target.loc[dates[day]] = w
    return backtest(target, prices, fill="next_close", initial_capital=capital)


def test_sigma_and_adv_are_point_in_time(prices):
    va = im.volatility_and_adv(prices, window=20)
    g = prices.xs("AAA", level="ticker")
    day = g.index[100]
    ret = g["close"].pct_change()
    assert va.loc[(day, "AAA"), "sigma"] == pytest.approx(ret.iloc[80:100].std())
    dv = g["close"] / g["adj_factor"] * g["volume"]
    assert va.loc[(day, "AAA"), "adv"] == pytest.approx(dv.iloc[80:100].mean())
    cut = prices[prices.index.get_level_values("date") <= day]
    np.testing.assert_allclose(
        im.volatility_and_adv(cut, 20).loc[(day, "AAA")], va.loc[(day, "AAA")]
    )
    # needs 16 of 20 earlier returns (80%): day 17 has returns 1..16, day 16 only 15
    assert np.isnan(va.loc[(g.index[16], "AAA"), "sigma"])
    assert va.loc[(g.index[17], "AAA"), "sigma"] == pytest.approx(ret.iloc[1:17].std())


def test_impact_of_one_trade_by_hand(prices):
    res = _run(prices, {50: {"AAA": 1.0, "BBB": 0.0}})
    k, trades = im.impact_drag(res, prices, y=1.0)
    t = trades.iloc[0]
    va = im.volatility_and_adv(prices).loc[(t["date"], "AAA")]
    frac = va["sigma"] * math.sqrt(abs(t["traded_value"]) / va["adv"])
    assert t["impact_frac"] == pytest.approx(frac)
    prev = res.equity.shift(1).fillna(res.initial_capital).loc[t["date"]]
    assert k.loc[t["date"]] == pytest.approx(frac * abs(t["traded_value"]) / prev)
    assert (k.drop(t["date"]) == 0).all()


def test_capacity_scales_with_the_square_root_of_size(prices):
    res = _run(
        prices, {d: {"AAA": float(d % 2), "BBB": float(1 - d % 2)} for d in range(30, 390, 5)}
    )
    out = im.capacity(res, prices, sizes=(1e5, 4e5))
    a, b = out["sizes"]
    assert b["annual_drag"] == pytest.approx(2 * a["annual_drag"])
    assert b["impact_bps_per_side"] == pytest.approx(2 * a["impact_bps_per_side"])
    assert b["max_participation"] == pytest.approx(4 * a["max_participation"])
    # break-even size on a winning record with the same trades (mean net return 0.05%/day)
    idx = res.net_returns.index
    win = BacktestResult(
        gross_returns=pd.Series(0.0005, index=idx),
        net_returns=pd.Series(0.0005, index=idx),
        weights=res.weights,
        trades=res.trades,
        equity=100_000.0 * 1.0005 ** pd.Series(np.arange(1, len(idx) + 1), index=idx),
        meta={"initial_capital": 100_000.0},
    )
    out = im.capacity(win, prices)
    k, _ = im.impact_drag(win, prices)
    size = out["break_even_size"]
    assert 0 < size < math.inf
    net = 0.0005 - k.to_numpy() * math.sqrt(size / 100_000.0)
    assert net.mean() == pytest.approx(0, abs=1e-12)
    low, high = out["break_even_size_band"]  # Y = 2 and Y = 0.5
    assert low == pytest.approx(size / 4) and high == pytest.approx(size * 4)


def test_losing_strategy_has_no_capacity_and_shorts_are_flagged(prices):
    res = _run(prices, {30: {"AAA": -1.0, "BBB": 0.5}})
    out = im.capacity(res, prices)
    assert out["needs_borrow"] is True
    assert out["short_share_of_gross"] == pytest.approx(
        (res.weights.clip(upper=0).abs().sum(axis=1) / res.weights.abs().sum(axis=1)).mean()
    )
    long_only = im.capacity(_run(prices, {30: {"AAA": 0.5, "BBB": 0.5}}), prices)
    assert long_only["needs_borrow"] is False and long_only["short_share_of_gross"] == 0
    # a record that loses money before impact works at no size
    idx = res.net_returns.index
    losing = BacktestResult(
        gross_returns=pd.Series(-0.001, index=idx),
        net_returns=pd.Series(-0.001, index=idx),
        weights=res.weights,
        trades=res.trades,
        equity=100_000.0 * (1 - 0.001) ** pd.Series(np.arange(1, len(idx) + 1), index=idx),
        meta={"initial_capital": 100_000.0},
    )
    assert im.capacity(losing, prices)["break_even_size"] == 0
    # a record without trades has no impact: no break-even size (null), with the note
    idle = BacktestResult(
        gross_returns=pd.Series(0.001, index=idx),
        net_returns=pd.Series(0.001, index=idx),
        weights=res.weights * 0.0,
        trades=res.trades.iloc[:0],
        equity=100_000.0 * (1 + 0.001) ** pd.Series(np.arange(1, len(idx) + 1), index=idx),
        meta={"initial_capital": 100_000.0},
    )
    out = im.capacity(idle, prices)
    assert out["break_even_size"] is None and out["break_even_size_band"] == [None, None]
    assert out["break_even_note"]


def test_trades_without_volume_history_are_counted_not_guessed(prices):
    res = _run(prices, {2: {"AAA": 1.0, "BBB": 0.0}, 60: {"AAA": 0.0, "BBB": 1.0}})
    out = im.capacity(res, prices)
    assert out["n_trades_unassessed"] == 1 and out["n_trades"] == 3


def test_zero_volume_bars_are_left_out(prices):
    p = prices.copy()
    g = p.xs("AAA", level="ticker")
    zero_day = g.index[90]
    p.loc[(zero_day, "AAA"), "volume"] = 0.0
    va = im.volatility_and_adv(p, window=20)
    dv = g["close"] / g["adj_factor"] * g["volume"]
    ret = g["close"] / g["close"].shift(1) - 1
    day = g.index[100]  # window = bars 80..99: day 90 and the returns into/out of it left out
    assert va.loc[(day, "AAA"), "adv"] == pytest.approx(dv.iloc[80:100].drop(zero_day).mean())
    kept = ret.iloc[80:100].drop([g.index[90], g.index[91]])
    assert va.loc[(day, "AAA"), "sigma"] == pytest.approx(kept.std())
    # a window with fewer than 80% valid bars gives no estimate (no guessing)
    q = prices.copy()
    q.loc[(g.index[85:91], "AAA"), "volume"] = 0.0
    assert np.isnan(im.volatility_and_adv(q, window=20).loc[(day, "AAA"), "adv"])
