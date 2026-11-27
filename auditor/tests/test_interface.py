"""The public interface B's known-answer tests are written against (the design notes section 6.1)."""

import inspect

import pandas as pd
import pytest

from auditor import costs, diagnostics
from auditor.contracts import DIAGNOSTICS
from auditor.types import validate_prices

SPEC = {
    "shift_test": ["strategy", "prices", "shift=1", "metric='sharpe'"],
    "fill_lag_test": ["strategy", "prices", "lag=1", "metric='sharpe'"],
    "cost_test": ["strategy", "prices", "sweep_bps=(0, 2, 5, 10, 20, 50)"],
    "purge_test": ["strategy", "prices", "embargo_days=None"],
    "time_split_test": ["strategy", "prices"],
    "expanding_refit_test": ["strategy", "prices"],
    "universe_test": ["strategy", "prices", "universe=None"],
    "oos_test": ["strategy", "prices", "split_date=None"],
    "truncation_test": ["strategy", "prices", "n_cuts=8"],
}


def _params(fn):
    out = []
    for p in inspect.signature(fn).parameters.values():
        out.append(p.name if p.default is inspect.Parameter.empty else f"{p.name}={p.default!r}")
    return out


def test_every_contract_diagnostic_exists():
    assert set(diagnostics.__all__) == set(DIAGNOSTICS) == set(SPEC)


@pytest.mark.parametrize("name", sorted(SPEC))
def test_diagnostic_signatures_match_spec(name):
    assert _params(getattr(diagnostics, name)) == SPEC[name]


def test_cost_signatures_match_spec():
    assert _params(costs.half_spread) == ["prices", "estimator='edge'", "window=21"]
    assert _params(costs.fees) == ["trades", "fee_table_version"]
    assert _params(costs.break_even_bps) == ["result"]


@pytest.mark.parametrize(
    "args, expected",
    [
        (("edge", 21, "fees-v2026.10"), "EDGE-21d-lag1 + fees-v2026.10"),
        (("corwin_schultz", 63, None), "CS-63d-lag1"),
        ((None, 0, None), "none"),
    ],
)
def test_cost_model_name(args, expected):
    assert costs.cost_model_name(*args) == expected


def _prices():
    idx = pd.MultiIndex.from_product(
        [pd.date_range("2024-01-02", periods=3, freq="B"), ["AAA", "BBB"]], names=["date", "ticker"]
    )
    return pd.DataFrame(
        {"open": 10.0, "high": 11.0, "low": 9.0, "close": 10.5, "volume": 1000}, index=idx
    )


def test_validate_prices_accepts_contract_frame():
    validate_prices(_prices())


@pytest.mark.parametrize(
    "mutate, msg",
    [
        (lambda p: p.assign(close=float("nan")), "NaN"),
        (lambda p: p.assign(high=8.0), "high < low"),
        (lambda p: p.drop(columns="volume"), "missing"),
        (lambda p: p.iloc[::-1], "sorted"),
        (lambda p: p.reset_index(level="ticker"), "MultiIndex"),
    ],
)
def test_validate_prices_rejects(mutate, msg):
    with pytest.raises(ValueError, match=msg):
        validate_prices(mutate(_prices()))
