import numpy as np
import pandas as pd
import pytest

from auditor.data import from_yfinance_frame, synthetic_prices
from auditor.types import validate_prices


def yf_frame():
    """Shape of yf.download(["AAA", "BBB"], auto_adjust=False) output."""
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"], name="Date")
    data = {}
    for t, base in (("AAA", 10.0), ("BBB", 50.0)):
        data[("Open", t)] = [base, base, base]
        data[("High", t)] = [base + 1, base + 1, base + 1]
        data[("Low", t)] = [base - 1, base - 1, base - 1]
        data[("Close", t)] = [base + 0.5, base + 0.5, base + 0.5]
        data[("Adj Close", t)] = [(base + 0.5) * 0.9, (base + 0.5) * 0.95, base + 0.5]
        data[("Volume", t)] = [1000, 2000, 3000]
    data[("Close", "BBB")][1] = np.nan  # a missing bar
    raw = pd.DataFrame(data, index=dates)
    raw.columns = pd.MultiIndex.from_tuples(raw.columns, names=["Price", "Ticker"])
    return raw


def test_total_return_adjustment_applies_one_factor_to_all_ohlc():
    p = from_yfinance_frame(yf_frame())
    validate_prices(p)
    row = p.loc[(pd.Timestamp("2024-01-02"), "AAA")]
    assert row[["open", "high", "low", "close"]].tolist() == pytest.approx(
        [10 * 0.9, 11 * 0.9, 9 * 0.9, 10.5 * 0.9]
    )
    assert row["volume"] == 1000  # volume is not price-adjusted


def test_split_only_keeps_yahoo_prices():
    p = from_yfinance_frame(yf_frame(), adjustment="split_only")
    assert p.loc[(pd.Timestamp("2024-01-02"), "AAA"), "close"] == 10.5


def test_missing_bar_is_dropped_and_counted():
    p = from_yfinance_frame(yf_frame())
    assert p.attrs["dropped_rows"] == {"BBB": 1}
    assert (pd.Timestamp("2024-01-03"), "BBB") not in p.index
    assert len(p) == 5


def test_inconsistent_bar_is_widened_and_listed():
    raw = yf_frame()
    raw[("Open", "AAA")] = [10.0, 12.0, 10.0]  # open above high on 2024-01-03
    p = from_yfinance_frame(raw, adjustment="split_only")
    assert p.attrs["ohlc_widened"] == ["2024-01-03|AAA"]
    assert p.loc[(pd.Timestamp("2024-01-03"), "AAA"), "high"] == 12.0


def test_rejects_auto_adjusted_frame():
    raw = yf_frame().drop(columns="Adj Close", level=0)
    with pytest.raises(ValueError, match="auto_adjust=False"):
        from_yfinance_frame(raw)


def test_synthetic_prices_are_valid_and_reproducible():
    a, b = synthetic_prices(seed=4), synthetic_prices(seed=4)
    validate_prices(a)
    pd.testing.assert_frame_equal(a, b)
    assert (a["high"] >= a[["open", "close"]].max(axis=1)).all()
    assert (a["low"] <= a[["open", "close"]].min(axis=1)).all()


@pytest.mark.network
def test_real_download_smoke(tmp_path):
    from auditor.data import load_prices

    p = load_prices(["SPY", "AAPL"], "2024-01-01", "2024-02-01", cache_dir=tmp_path)
    validate_prices(p)
    assert set(p.index.get_level_values("ticker")) == {"AAPL", "SPY"}
    assert load_prices(["AAPL", "SPY"], "2024-01-01", "2024-02-01", cache_dir=tmp_path).equals(p)
