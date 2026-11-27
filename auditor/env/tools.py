"""Audit tools that work on any backtest code (the design notes section 6.5).

The multi-turn auditor reads code and calls these tools; every tool runs the code in the
sandbox (:mod:`auditor.sandbox`) with the market-data stand-in, so it needs nothing
template-specific. Template instances are audited the same way as real notebooks (their
rendered code plus a hidden cell that loads ``prices``), so training and real use go
through identical tools.

* :func:`run_case` - run the code; printed output, errors and the variables left.
* :func:`truncation_test` - re-run with the market data cut at several dates; any time
  series whose values on or before a cut date change was computed from later data
  (look-ahead, full-sample fits, centred windows, backfilling). Variables that differ
  between two identical full runs (randomness) are reported separately, not as evidence.
* :func:`patch_and_run` - replace some lines, re-run, and compare printed output: how the
  auditor tests a suspected flaw by fixing it (a later fill, adding costs, a time-ordered
  split, reporting out of sample, another universe).
* :func:`positions_test` - take the strategy's positions (a time series the code computed:
  what it holds after each close) and evaluate them independently of the code's own
  accounting with our engine: Sharpe filled at the decision's close and at the next close,
  annual turnover, the break-even cost per side and the realistic cost per side of those
  trades (spread model plus fees).

All results are JSON-safe dicts with numbers rounded to 4 significant digits.
"""

from __future__ import annotations

import difflib
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from auditor.sandbox import SandboxResult, run_cells
from auditor.sandbox.data import default_stores
from auditor.sft.format import r4

TIMESERIES = "*timeseries*"
STDOUT_LINES = 30
TRADING_DAYS = 252


@dataclass
class Case:
    """Code to audit. ``cells`` is what the auditor sees (line numbers count over the cells
    joined with newlines); ``setup`` cells run first and are not shown (e.g. loading
    ``prices`` for a template)."""

    cells: list[str]
    setup: list[str] = field(default_factory=list)
    python: str | None = None
    files: Mapping[str, str | Path] = field(default_factory=dict)
    timeout: float = 300.0
    stores: list[str] | None = None
    fundamentals: str | None = None  # the fundamentals table served to the setup (cut too)
    _cache: dict = field(default_factory=dict, repr=False)

    @property
    def code(self) -> str:
        return "\n".join(self.cells)

    @property
    def n_lines(self) -> int:
        return len(self.code.splitlines())


def _run(case: Case, cells: Sequence[str] | None = None, cut=None, outputs=()) -> SandboxResult:
    cells = list(case.cells if cells is None else cells)
    key = (tuple(cells), None if cut is None else str(cut), tuple(outputs))
    if key not in case._cache:
        case._cache[key] = run_cells(
            [*case.setup, *cells],
            outputs=outputs,
            timeout=case.timeout,
            files=case.files,
            python=case.python,
            data={"stores": case.stores or default_stores(), "cut": cut,
                  "fundamentals": case.fundamentals},  # fmt: skip
        )
    return case._cache[key]


def _tail(text: str, n: int = STDOUT_LINES) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return "\n".join(lines[-n:])


def _status(r: SandboxResult, n_setup: int) -> dict[str, Any]:
    out: dict[str, Any] = {"status": r.status}
    if r.status != "ok":
        failed = r.failed_cell
        out["error"] = r.error or r.note
        if failed is not None:
            out["failed_cell"] = failed - n_setup
    if r.data_requests:
        out["missing_data"] = r.data_requests[:5]
    return out


def run_case(case: Case) -> dict[str, Any]:
    r = _run(case, outputs=(TIMESERIES,))
    data_vars = [
        {k: v[k] for k in ("name", "type", "shape") if k in v}
        for v in r.variables
        if v["type"] in ("Series", "DataFrame", "ndarray", "float", "int", "float64")
    ][:25]
    return {**_status(r, len(case.setup)), "printed": _tail(r.stdout), "variables": data_vars}


# what the strategy decides to hold (look-ahead matters here; a forward-looking label or a
# backfilled data column changing is not by itself evidence)
DECISION = re.compile(
    r"weight|position|signal|pred|holding|alloc|exposure|asset_flow|asset_value|orders|trades",
    re.IGNORECASE,
)


def _naive(idx: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return idx.tz_localize(None) if idx.tz is not None else idx


def _series_frames(r: SandboxResult) -> dict[str, pd.DataFrame]:
    out = {}
    for name, v in r.outputs.items():
        if isinstance(v, pd.Series):
            v = v.to_frame()
        if isinstance(v, pd.DataFrame) and isinstance(v.index, pd.DatetimeIndex) and len(v):
            v = v.set_axis(_naive(v.index), axis=0)
            v = v.loc[~v.index.duplicated(keep="last"), ~v.columns.duplicated()]
            out[name] = v
    return out


def _first_difference(a: pd.DataFrame, b: pd.DataFrame, until: pd.Timestamp) -> str | None:
    """The first date on or before ``until`` where ``b`` differs from ``a`` (None: same)."""
    a = a[a.index <= until]
    if len(a) == 0:
        return None
    b = b[~b.index.duplicated(keep="last")].reindex(index=a.index, columns=a.columns)
    x = a.to_numpy(dtype=float)
    y = b.to_numpy(dtype=float)
    nan_x, nan_y = np.isnan(x), np.isnan(y)
    with np.errstate(invalid="ignore"):
        diff = np.abs(np.where(nan_x | nan_y, 0.0, x - y)) > 1e-9 * np.maximum(1.0, np.abs(x))
    bad = (nan_x != nan_y) | diff
    rows = np.flatnonzero(bad.any(axis=1))
    return str(a.index[rows[0]].date()) if rows.size else None


def _same(a: pd.DataFrame, b: pd.DataFrame, until: pd.Timestamp) -> bool:
    return _first_difference(a, b, until) is None


def _cut_dates(series: Mapping[str, pd.DataFrame], n_cuts: int) -> list[pd.Timestamp]:
    """``n_cuts`` dates at 20%...80% of the span where the strategy holds positions (from
    the first non-zero decision to the end of the decision series; all series' dates when
    there is no decision series), each moved forward to the next date that ends a run of
    days with a position (look-ahead filled with a default such as 0 shows only where the
    position is not the default)."""
    held_by = [v.fillna(0.0).astype(float).abs().sum(axis=1) > 0
               for name, v in series.items() if DECISION.search(name)]  # fmt: skip
    active = pd.concat(held_by, axis=1).fillna(False).astype(bool).any(axis=1) if held_by else None
    if active is None or not active.any():
        first = min(v.index.min() for v in series.values())
        last = max(v.index.max() for v in series.values())
        return sorted({(first + (last - first) * q).normalize()
                       for q in np.linspace(0.2, 0.8, n_cuts)})  # fmt: skip
    active = active[active.idxmax() :]
    held = active.astype(float).rolling(5).sum() == 5  # a position on each of the last 5 days
    cuts = set()
    for q in np.linspace(0.2, 0.8, n_cuts):
        target = active.index[0] + (active.index[-1] - active.index[0]) * q
        later = held[(held.index >= target) & held]
        cuts.add((later.index[0] if len(later) else target).normalize())
    return sorted(cuts)


def truncation_test(case: Case, n_cuts: int = 4, start: str | None = None) -> dict[str, Any]:
    """Cut the data at ``n_cuts`` dates spread over the period the strategy holds positions
    (:func:`_cut_dates`) and list the series whose values up to the cut date change, with
    the first date that changes. With ``start`` (the first reported day), only the reported
    period is tested: the cuts fall after it and only values from it on are compared, so a
    change that comes from earlier data used legitimately (a parameter search scored before
    the reported period) is not listed; the model no longer has to compare cut dates with
    the report start itself (it did not, 2026-10-27: most false alarms of the GRPO model)."""
    since = None
    if start is not None:
        try:
            since = pd.Timestamp(str(start))
        except (ValueError, TypeError):
            return {"status": "invalid", "error": f"start must be a date (YYYY-MM-DD), got {start!r}"}
    full = _run(case, outputs=(TIMESERIES,))
    if full.status != "ok":
        return {**_status(full, len(case.setup)), "tested": False}
    again = _run(case, cells=[*case.cells, "pass  # second identical run"], outputs=(TIMESERIES,))
    series = _series_frames(full)
    repeat = _series_frames(again)
    if not series:
        return {"status": "ok", "tested": False, "reason": "the code leaves no time series"}
    end = max(v.index.max() for v in series.values())
    noisy = sorted(n for n, v in series.items() if n not in repeat or not _same(v, repeat[n], end))
    if since is not None:  # the reported period only
        series = {n: v[v.index >= since] for n, v in series.items()}
        series = {n: v for n, v in series.items() if len(v)}
        if not series:
            return {"status": "ok", "tested": False, "from": str(since.date()),
                    "reason": "no time series has values on or after start"}  # fmt: skip
    cuts = _cut_dates({n: v for n, v in series.items() if n not in noisy} or series, n_cuts)
    changed: dict[str, list[str]] = {}
    first_diff: dict[str, str] = {}
    crashed, absent = [], set()
    for cut in cuts:
        r = _run(case, cut=cut, outputs=(TIMESERIES,))
        if r.status != "ok":
            crashed.append({"cut": str(cut.date()), "error": (r.error or r.note or "")[-200:]})
            continue
        part = _series_frames(r)
        for name, v in series.items():
            if name in noisy or not (v.index <= cut).any():
                continue  # random, or starts after the cut: nothing to compare
            if name not in part:
                absent.add(name)
                continue
            d = _first_difference(v, part[name], cut)
            if d is not None:
                changed.setdefault(name, []).append(str(cut.date()))
                first_diff[name] = min(first_diff.get(name, d), d)
    out = {
        "status": "ok",
        "tested": True,
        **({"from": str(since.date())} if since is not None else {}),
        "cuts": [str(c.date()) for c in cuts],
        "series_checked": len(series) - len(noisy),
        "decision_series": sorted(n for n in series if DECISION.search(n) and n not in noisy),
        "changed": changed,
        "first_difference": first_diff,
        "decision_changed": sorted(n for n in changed if DECISION.search(n)),
        "crashed_at": crashed,
        "absent_after_cut": sorted(absent),
        "nondeterministic": noisy,
    }
    if not full.data_served and not changed:
        out.update(
            tested=False,
            reason="the code read no market data through the sandbox's "
            "data loaders (e.g. it reads local files), so cutting the data tests nothing",
        )
    elif len(crashed) == len(cuts):
        out.update(tested=False, reason="the code fails on every shortened data set")
    return out


_RETURNS = ("report_returns", "test_returns", "net_returns", "strategy_returns", "returns",
            "pnl", "daily_returns", "rets")  # fmt: skip


def _returns_series(r: SandboxResult) -> tuple[str, pd.Series] | None:
    """The run's strategy returns (the first well-known name present, one column)."""
    frames = _series_frames(r)
    for name in _RETURNS:
        v = frames.get(name)
        if v is not None and v.shape[1] == 1:
            return name, v.iloc[:, 0].astype(float)
    return None


def _check_edits(edits: Any, n_lines: int) -> str | None:
    if not isinstance(edits, list) or not 1 <= len(edits) <= 20:
        return "edits must be a list of 1 to 20 {line, new} objects"
    seen = set()
    for e in edits:
        if not isinstance(e, Mapping) or set(e) - {"line", "new"} or "line" not in e:
            return "each edit is an object with 'line' and 'new'"
        n = e["line"]
        if isinstance(n, bool) or not isinstance(n, int):
            return "line must be an integer"
        if not 1 <= n <= n_lines:
            return f"line {n} is outside 1..{n_lines}"
        if n in seen:
            return f"line {n} is edited twice"
        if not isinstance(e.get("new", ""), str):
            return "new must be a string"
        seen.add(n)
    return None


def patch_and_run(case: Case, edits: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Apply ``edits`` (``{"line": n, "new": text}``: replace line n of the shown code; ``new``
    may hold several lines or be empty to delete it), re-run, and compare printed output.
    When both runs leave a strategy-returns series (``report_returns``, ``net_returns``,
    ``pnl``, ...) on the same days, also compare their Sharpe ratios (Memmel's paired test:
    the change ``before - after`` and its z-score); on different days (e.g. the fix reports
    another period), only the two Sharpe ratios."""
    lines = case.code.splitlines()
    problem = _check_edits(edits, len(lines))
    if problem:
        return {"status": "invalid", "error": problem}
    for e in sorted(edits, key=lambda e: -e["line"]):
        new = e.get("new", "")
        lines[e["line"] - 1 : e["line"]] = new.splitlines() if new else []
    before = _run(case, outputs=(TIMESERIES,))
    after = _run(case, cells=["\n".join(lines)], outputs=(TIMESERIES,))
    b, a = _tail(before.stdout), _tail(after.stdout)
    diff = [
        ln
        for ln in difflib.unified_diff(b.splitlines(), a.splitlines(), lineterm="", n=0)
        if ln[:1] in "+-" and not ln.startswith(("+++", "---"))
    ]
    out = {
        "before": _status(before, len(case.setup)),
        "after": _status(after, len(case.setup)),
        "printed_before": b,
        "printed_after": a,
        "changed_lines": diff[:20],
        "identical_output": b == a,
    }
    rb, ra = _returns_series(before), _returns_series(after)
    if rb and ra and rb[0] == ra[0]:
        from auditor.inject.effects import paired_sharpe_test
        from auditor.metrics import sharpe

        x, y = rb[1].fillna(0.0), ra[1].fillna(0.0)
        if x.index.equals(y.index):  # same days: the paired test applies
            try:
                t = paired_sharpe_test(x, y)
            except ValueError:  # fewer than 30 days
                pass
            else:
                out["sharpe_change"] = r4({"series": rb[0], "before": t["flawed"],
                                           "after": t["fixed"], "difference": t["delta"],
                                           "z": t["z"] if math.isfinite(t["z"]) else None,
                                           "n_days": t["n_days"]})  # fmt: skip
        elif len(x) > 1 and len(y) > 1:  # e.g. another reported period: no paired test
            out["sharpe_change"] = r4({"series": rb[0], "before": sharpe(x), "after": sharpe(y),
                                       "days_before": len(x), "days_after": len(y),
                                       "note": "different days, so no paired test"})  # fmt: skip
    return out


def _store_prices(symbols: Sequence[str], stores: Sequence[str]) -> pd.DataFrame | None:
    """The store's bars for ``symbols`` back in our price format (section 6.1), or None if a
    symbol is missing. The store keeps Yahoo's convention (see
    :func:`auditor.sandbox.data.yahoo_frame`); the split factor (for per-share fees) comes
    from our downloaded prices (universe, fundamentals companies), 1 for other symbols."""
    frames = {}
    for sym in symbols:
        path = next((Path(r) / f"{str(sym).upper()}.csv" for r in stores
                     if (Path(r) / f"{str(sym).upper()}.csv").exists()), None)  # fmt: skip
        if path is None:
            return None
        y = pd.read_csv(path, index_col=0, parse_dates=True).dropna()
        f = y["adj_close"] / y["close"]
        frames[str(sym)] = pd.DataFrame({
            "open": y["open"] * f, "high": y["high"] * f, "low": y["low"] * f,
            "close": y["adj_close"], "volume": y["volume"], "adj_factor": f,
            "split_factor": _split_factors(str(sym)).reindex(y.index).fillna(1.0)})  # fmt: skip
    px = pd.concat(frames, names=["ticker", "date"]).swaplevel().sort_index()
    return px


def _split_factors(symbol: str) -> pd.Series:
    return _universe_split_factors().get(symbol, pd.Series(dtype=float))


_SPLITS: dict[str, pd.Series] = {}


def _universe_split_factors() -> dict[str, pd.Series]:
    """Split factors of our downloaded prices: the template universe, then the fundamentals
    companies (each file only if it exists)."""
    if not _SPLITS:
        from auditor.fundamentals import FUND_PRICES_PATH, load_fund_prices
        from auditor.universe import UNIVERSE_PATH, load_universe_prices

        for path, load in ((FUND_PRICES_PATH, load_fund_prices),
                           (UNIVERSE_PATH, load_universe_prices)):  # fmt: skip
            if path.exists():
                sf = load()["split_factor"]
                _SPLITS.update({t: g.droplevel("ticker") for t, g in sf.groupby(level="ticker")})
    return _SPLITS


def _daily_positions(r: SandboxResult, variable: str, symbol: Any) -> pd.DataFrame | str:
    """The positions variable as a daily date x symbol frame, or why it is not one."""
    w = r.outputs.get(variable)
    if isinstance(w, pd.Series):
        if symbol is None:
            return ("the positions are a Series (one asset): pass symbol, the ticker it holds "
                    "(e.g. the TICKER the code downloads)")  # fmt: skip
        w = w.to_frame(str(symbol))
    if not isinstance(w, pd.DataFrame) or not isinstance(w.index, pd.DatetimeIndex):
        note = r.output_notes.get(variable)
        return f"{variable} is not a time series of positions" + (f" ({note})" if note else "")
    w = w.set_axis(_naive(w.index), axis=0)
    w = w[~w.index.duplicated(keep="last")].sort_index()
    if len(w) < 30:
        return f"{variable} has fewer than 30 dates"
    if pd.Series(w.index).diff().dt.days.median() > 4 or (w.index.normalize() != w.index).any():
        return (f"{variable} is not daily (one row per trading day after the close); give "
                "daily positions")  # fmt: skip
    w.columns = [str(c) for c in w.columns]
    w = w.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    if not np.isfinite(w.to_numpy()).all():
        return f"{variable} has infinite values"
    return w


def positions_test(
    case: Case, variable: str, symbol: str | None = None, start: str | None = None
) -> dict[str, Any]:
    """Evaluate the positions in ``variable`` (Series for one ``symbol``, or a DataFrame with
    one column per symbol; weights as fractions of equity, decided after each daily close)
    independently of the code's own accounting, with our backtest engine on the store's
    prices (positions drift between changes; no costs). Two fills: at the decision's own
    close (what a same-bar fill assumes) and at the next close. From ``start`` (e.g. the
    first reported date) if given. Returns both Sharpe ratios, the next-close fill's annual
    gross return, annual turnover and break-even cost per side, and the realistic cost per
    side of its trades (spread model range plus exchange and broker fees, bps)."""
    from auditor.engine import backtest
    from auditor.inject import effects as fx
    from auditor.metrics import annual_turnover, break_even_bps, sharpe

    if not isinstance(variable, str) or not variable.isidentifier():
        return {"status": "invalid", "error": "variable must be a variable name"}
    if start is not None:
        try:
            start = pd.Timestamp(start)
        except (ValueError, TypeError):
            return {"status": "invalid", "error": "start must be a date such as 2018-01-01"}
    r = _run(case, outputs=(variable,))
    if r.status != "ok":
        return _status(r, len(case.setup))
    w = _daily_positions(r, variable, symbol)
    if isinstance(w, str):
        return {"status": "invalid", "error": w}
    stores = case.stores or default_stores()
    prices = _store_prices(list(w.columns), stores)
    if prices is None:
        return {"status": "invalid", "error": f"no prices for some of {list(w.columns)[:5]}"}
    dates = prices.index.get_level_values("date").unique()
    w = w[w.index.isin(dates)]
    window = prices[(prices.index.get_level_values("date") >= w.index[0])
                    & (prices.index.get_level_values("date") <= w.index[-1])]  # fmt: skip
    targets = w.copy()  # trade only when the positions change; drift in between
    targets.loc[~w.ne(w.shift(1)).any(axis=1)] = np.nan
    meta = {"report_start": str((start or w.index[0]).date())}
    try:
        runs = {fill: backtest(targets, window, fill=fill, meta=meta)
                for fill in ("same_close", "next_close")}  # fmt: skip
        same, later = (fx.restrict(runs[f]) for f in ("same_close", "next_close"))
    except ValueError as e:  # e.g. a position on a day the asset has no bar
        return {"status": "invalid", "error": str(e)[:300]}
    turnover = annual_turnover(later)
    be = break_even_bps(later)
    out = {
        "status": "ok",
        "from": meta["report_start"],
        "n_days": int(len(later.net_returns)),
        "sharpe_same_bar_fill": sharpe(same.net_returns),
        "sharpe_next_close_fill": sharpe(later.net_returns),
        "annual_gross_return": float(later.net_returns.mean() * TRADING_DAYS),
        "annual_turnover": turnover,
        "break_even_bps": be if math.isfinite(be) and be > 0 else None,
    }
    if len(later.trades) == 0:
        out["note"] = "no trades"
    elif not be > 0:
        out["note"] = "no gross profit to spend on costs"
    try:
        c = fx.cost_effect(runs["next_close"], prices)
        out["realistic_cost_bps"] = [c["cost_range_bps"][0], c["cost_range_bps"][1]]
    except (ValueError, KeyError) as e:  # no spread estimate for these trades
        out["realistic_cost_bps"] = None
        out["cost_note"] = str(e)[:200]
    if out["realistic_cost_bps"] and not all(map(math.isfinite, out["realistic_cost_bps"])):
        out["realistic_cost_bps"] = None
    return r4(out)


TOOLS = {
    "run": run_case,
    "truncation_test": truncation_test,
    "patch_and_run": patch_and_run,
    "positions_test": positions_test,
}
