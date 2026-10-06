"""Layer 3 of the cost model (context.md section 5.2): fixed fees from dated official schedules.

* SEC Section 31 fee on sells: rate ($ per million of sale proceeds) in force on the trade date.
* FINRA Trading Activity Fee on sells: $ per share sold, capped per trade, by trade date.
* Broker commission on every order: IBKR Pro Fixed, ``min(max(0.005 x shares, $1), 1% x value)``.

Tables live in ``data/fees/<version>.json`` with an effective date, official source link and
verbatim quote for every rate. Per-share charges use the number of shares actually traded, so
trade prices must be the prices actually traded (not split- or dividend-adjusted): pass
``raw_price`` per trade, or use :func:`make_fee_fn`, which converts the engine's adjusted
fill prices with the loader's ``adj_factor`` and ``split_factor``.

Fees depend on order size (the $1 minimum), so they depend on the account size the backtest
assumes; templates use $100,000 by default (an individual analyst).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from auditor.types import BacktestResult

FEES_DIR = Path(__file__).resolve().parents[2] / "data" / "fees"
DEFAULT_FEE_TABLE = "fees-v2026.10"


@lru_cache(maxsize=8)
def load_fee_table(version: str) -> dict:
    path = FEES_DIR / f"{version}.json"
    if not path.exists():
        raise ValueError(f"unknown fee table {version!r} (no {path.name} in data/fees)")
    table = json.loads(path.read_text())
    if table.get("version") != version:
        raise ValueError(f"{path.name} declares version {table.get('version')!r}")
    for key in ("sec_section31", "finra_taf"):
        dates = [pd.Timestamp(r["effective_date"]) for r in table[key]["rates"]]
        if dates != sorted(dates) or len(set(dates)) != len(dates):
            raise ValueError(f"{key} effective dates must be strictly increasing")
        if any(_is_negative(v) for r in table[key]["rates"] for v in r.values()):
            raise ValueError(f"{key} has a negative rate")
    if any(_is_negative(v) for v in table["commission"].values()):
        raise ValueError("commission has a negative value")
    return table


def _is_negative(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and v < 0


def _in_force(dates: pd.Series, rates: list[dict], fields: tuple[str, ...]) -> list[np.ndarray]:
    """Rates in force on each date (the last row with effective_date <= date)."""
    starts = pd.DatetimeIndex([pd.Timestamp(r["effective_date"]) for r in rates])
    d = pd.DatetimeIndex(pd.to_datetime(dates)).normalize()
    if d.isna().any():
        raise ValueError("trades with a missing date")
    pos = starts.searchsorted(d, side="right") - 1
    if (pos < 0).any():
        raise ValueError(f"trade dated {d[pos < 0][0].date()} is before the fee table starts")
    return [np.array([rates[i][f] for i in pos], dtype=float) for f in fields]


def fee_breakdown(trades: pd.DataFrame, fee_table_version: str = DEFAULT_FEE_TABLE) -> pd.DataFrame:
    """Dollar fees per trade row: ``commission``, ``sec_fee``, ``taf``, ``total``.

    ``trades`` needs ``date``, ``traded_value`` (signed; sells < 0) and either ``raw_price``
    (price actually traded) or ``price`` (assumed unadjusted).
    """
    t = load_fee_table(fee_table_version)
    if len(trades) == 0:
        return pd.DataFrame(columns=["commission", "sec_fee", "taf", "total"], dtype=float)
    value = trades["traded_value"].to_numpy(dtype=float)
    price = trades["raw_price" if "raw_price" in trades else "price"].to_numpy(dtype=float)
    if not np.isfinite(value).all():
        raise ValueError("traded_value must be finite")
    if (price <= 0).any() or not np.isfinite(price).all():
        raise ValueError("trade prices must be positive and finite")
    notional = np.abs(value)
    shares = notional / price
    sell = value < 0

    c = t["commission"]
    first = pd.DatetimeIndex(pd.to_datetime(trades["date"])).normalize().min()
    if first < pd.Timestamp(c["applied_from"]):
        raise ValueError(f"trade dated {first.date()} is before the commission schedule starts")
    commission = np.minimum(
        np.maximum(c["per_share"] * shares, c["min_per_order"]),
        c["max_pct_of_trade_value"] * notional,
    )
    commission[notional == 0] = 0.0

    (sec_rate,) = _in_force(trades["date"], t["sec_section31"]["rates"], ("rate",))
    sec_fee = np.where(sell, sec_rate * notional / 1e6, 0.0)

    taf_rate, taf_max = _in_force(
        trades["date"], t["finra_taf"]["rates"], ("per_share", "max_per_trade")
    )
    taf = np.minimum(taf_rate * shares, taf_max)
    taf = np.where(sell & (price >= taf_rate), taf, 0.0)

    out = pd.DataFrame(
        {"commission": commission, "sec_fee": sec_fee, "taf": taf}, index=trades.index
    )
    out["total"] = out.sum(axis=1, skipna=False)
    return out


def fees(trades: pd.DataFrame, fee_table_version: str) -> pd.Series:
    """Total dollar fees per trade row (section 6.1 signature)."""
    return fee_breakdown(trades, fee_table_version)["total"]


def _raw_price_multiplier(prices: pd.DataFrame) -> pd.Series:
    """(date, ticker) -> split_factor / adj_factor, which turns an adjusted price into the
    price actually traded."""
    missing = [c for c in ("adj_factor", "split_factor") if c not in prices.columns]
    if missing:
        raise ValueError(
            f"prices lack {missing}; per-share fees need traded prices "
            "(re-run scripts/download_prices.py)"
        )
    return prices["split_factor"] / prices["adj_factor"]


def with_raw_prices(trades: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    mult = _raw_price_multiplier(prices)
    key = pd.MultiIndex.from_arrays([pd.DatetimeIndex(trades["date"]), trades["ticker"]])
    m = mult.reindex(key).to_numpy(dtype=float)
    if np.isnan(m).any():
        raise ValueError("no adjustment factors for some trades")
    return trades.assign(raw_price=trades["price"].to_numpy(dtype=float) * m)


def make_fee_fn(fee_table_version: str, prices: pd.DataFrame):
    """A ``fee_fn`` for :func:`auditor.engine.backtest` (one day's trades -> dollar fees)."""
    load_fee_table(fee_table_version)  # fail early on a bad version
    _raw_price_multiplier(prices)

    def fee_fn(day: pd.DataFrame) -> np.ndarray:
        return fees(with_raw_prices(day, prices), fee_table_version).to_numpy()

    return fee_fn


def fee_bps(
    result: BacktestResult, prices: pd.DataFrame, fee_table_version: str = DEFAULT_FEE_TABLE
) -> float:
    """Average fees per side in bps of traded value for ``result``'s trades (NaN if none)."""
    tr = result.trades
    if len(tr) == 0:
        return float("nan")
    total = fees(with_raw_prices(tr, prices), fee_table_version).sum()
    return float(1e4 * total / tr["traded_value"].abs().sum())
