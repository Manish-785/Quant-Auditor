"""Diagnostics (the design notes section 6.1, contract v3).

Each diagnostic re-runs a strategy with one methodology detail changed and returns a
:class:`~auditor.types.DiagnosticResult`: ``before`` is the strategy as written (its
``default_knobs``), ``after`` the changed run, both on the strategy's **reported period**
(``meta["report_start"]``). Diagnostics never decide the verdict.

They are built from the same pieces as bug injection (:mod:`auditor.inject`): the change a
diagnostic makes is the ``fix`` of the flaw it targets, and the statistics come from
:mod:`auditor.inject.effects`. So the evidence the auditor sees for a flawed item reproduces
exactly the effect its severity label was computed from (tested). The exception is
look-ahead: a diagnostic cannot know which line looks ahead, so the label uses the true fix,
while the evidence is ``shift_test`` (delay the whole signal; a weak proxy, also large for
clean fast strategies) and ``truncation_test`` (do reported weights up to day t change when
prices after t are removed? A direct detector of any use of future data).

``details`` always holds ``report_start`` and, for comparisons, ``z`` (one-sided severity
uses z >= 2; see :mod:`auditor.inject.effects`), clipped to +-99. Results are JSON-safe:
non-finite numbers (e.g. the break-even of a strategy that never trades) become ``None``.

Evidence states only what running the code shows: ``cost_model`` is ``"as_written"`` for
re-runs that keep the strategy's own costs (the diagnostic does not know them; a missing
cost shows up as ``cost_test``'s measured ``cost_charged_bps`` of 0), and the parameter-search
fields of ``oos_test`` are filled for every strategy that searches, flawed or not.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from auditor.costs.fees import DEFAULT_FEE_TABLE
from auditor.costs.model import SPREAD_MODEL
from auditor.inject import effects as fx
from auditor.metrics import daily_turnover, total_return
from auditor.types import TRADING_DAYS, BacktestResult, DiagnosticResult, Strategy
from auditor.universe import reference_universe

__all__ = [
    "shift_test",
    "fill_lag_test",
    "cost_test",
    "purge_test",
    "time_split_test",
    "expanding_refit_test",
    "universe_test",
    "oos_test",
    "truncation_test",
]

REALISTIC_COST_MODEL = f"{SPREAD_MODEL} + {DEFAULT_FEE_TABLE}"
AS_WRITTEN = "as_written"  # cost model of re-runs that keep the strategy's own cost line
Z_CLIP = 99.0


# ------------------------------------------------------------------ helpers


def _z(z: float) -> float:
    return float(np.clip(z, -Z_CLIP, Z_CLIP)) if not math.isnan(z) else 0.0


def _knobs(strategy: Strategy) -> dict[str, Any]:
    return dict(strategy.default_knobs)


def _require(strategy: Strategy, knob: str, name: str) -> None:
    if knob not in strategy.default_knobs:
        raise TypeError(f"{name} needs the {knob!r} knob; {strategy.name} has none")


def _run(strategy: Strategy, prices: pd.DataFrame, **change: Any) -> BacktestResult:
    """``strategy.run`` with ``change`` applied, cached on the strategy instance (several
    diagnostics share the as-written run)."""
    cache = getattr(strategy, "_cache", None)
    knobs = {**_knobs(strategy), **change}
    key = ("run", id(prices), prices.shape, repr(sorted(knobs.items())))
    if cache is not None and key in cache:
        return cache[key]
    result = strategy.run(prices, **change)
    if cache is not None:
        cache[key] = result
    return result


def _signal_ns(strategy: Strategy, prices: pd.DataFrame, **change: Any) -> dict[str, Any]:
    cache = getattr(strategy, "_cache", None)
    knobs = {**_knobs(strategy), **change}
    key = ("ns", id(prices), prices.shape, repr(sorted(knobs.items())))
    if cache is not None and key in cache:
        return cache[key]
    _, ns = strategy.signal(prices, **change)
    if cache is not None:
        cache[key] = ns
    return ns


def _safe(x: Any) -> Any:
    """JSON-safe copy: non-finite floats -> None (numpy scalars -> Python)."""
    if isinstance(x, dict):
        return {k: _safe(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_safe(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def _num(x: Any) -> float:
    return math.nan if x is None else float(x)


def _result(name, metric, before, after, cost_model, details) -> DiagnosticResult:
    return {
        "diagnostic": name,
        "metric": metric,
        "before": _safe(float(before)),
        "after": _safe(float(after)),
        "cost_model": cost_model,
        "details": _safe(details),
    }


def _compare(
    name: str, strategy: Strategy, prices: pd.DataFrame, change: dict, metric: str
) -> DiagnosticResult:
    """As written vs ``change`` on the as-written reported days (paired Sharpe test)."""
    before = _run(strategy, prices)
    after = _run(strategy, prices, **change)
    start = fx.report_start(before)
    a, b = before.net_returns.loc[start:], after.net_returns.loc[start:]
    test = fx.paired_sharpe_test(a, b)
    if metric == "sharpe":
        vb, va = test["flawed"], test["fixed"]
    elif metric == "total_return":
        vb, va = total_return(a), total_return(b)
    else:
        raise ValueError(f"metric must be 'sharpe' or 'total_return', not {metric!r}")
    details = {
        "change": {k: v for k, v in change.items()},
        "report_start": str(start.date()),
        "n_days": test["n_days"],
        "sharpe_before": test["flawed"],
        "sharpe_after": test["fixed"],
        "delta_sharpe": test["delta"],
        "z": _z(test["z"]),
        "test": test["test"],
    }
    return _result(name, metric, vb, va, AS_WRITTEN, details)


# ------------------------------------------------------------------ diagnostics


def shift_test(
    strategy: Strategy, prices: pd.DataFrame, shift: int = 1, metric: str = "sharpe"
) -> DiagnosticResult:
    """LOOKAHEAD_SHIFT (proxy): re-run with the signal delayed ``shift`` more bars. A strategy
    that peeks one bar ahead collapses; but a clean fast strategy can also lose most of its
    edge from one bar of delay, so read it together with the code and ``truncation_test``."""
    k = _knobs(strategy)
    return _compare(
        "shift_test", strategy, prices, {"signal_lag": int(k["signal_lag"]) + shift}, metric
    )


def fill_lag_test(
    strategy: Strategy, prices: pd.DataFrame, lag: int = 1, metric: str = "sharpe"
) -> DiagnosticResult:
    """SAME_BAR_FILL: re-run with every fill ``lag`` bars later (a same-close fill becomes a
    next-close fill, exactly the fix of the flaw)."""
    k = _knobs(strategy)
    return _compare(
        "fill_lag_test", strategy, prices, {"signal_lag": int(k["signal_lag"]) + lag}, metric
    )


def cost_test(
    strategy: Strategy, prices: pd.DataFrame, sweep_bps: Sequence[float] = (0, 2, 5, 10, 20, 50)
) -> DiagnosticResult:
    """COSTS_MISSING: ``before`` = Sharpe as written, ``after`` = Sharpe with the realistic
    cost model (spread model v1 + dated fees). ``details``: break-even cost (from the
    cost-free run), the section 5.2 cost range, turnover, the severity rule's label, and the
    Sharpe at each flat cost in ``sweep_bps`` (net = gross - cost x turnover on the cost-free
    run, exact up to the small effect of paying costs from cash)."""
    free = _run(strategy, prices, cost_model="none")
    eff = fx.cost_effect(free, prices)
    before = _run(strategy, prices)
    start = fx.report_start(before)
    details: dict[str, Any] = {
        "report_start": str(start.date()),
        "cost_charged_bps": _charged_bps(before),
        **{k: v for k, v in eff.items() if k not in ("metric", "test")},
    }
    try:
        real = _run(strategy, prices, cost_model=REALISTIC_COST_MODEL)
        after = fx.annual_sharpe(real.net_returns.loc[start:])
    except ValueError as e:  # e.g. a stock traded before its spread estimate exists
        after = math.nan
        details["realistic_cost_error"] = str(e)
    r = fx.restrict(free)
    turnover, gross = daily_turnover(r).to_numpy(), r.gross_returns.to_numpy()
    sweep = {}
    for bps in sweep_bps:
        net = gross - bps / 1e4 * turnover
        sd = net.std(ddof=1)
        sweep[f"{bps:g}"] = float(math.sqrt(TRADING_DAYS) * net.mean() / sd) if sd > 0 else 0.0
    details["sweep_sharpe"] = sweep
    sb = fx.annual_sharpe(before.net_returns.loc[start:])
    return _result("cost_test", "sharpe", sb, after, REALISTIC_COST_MODEL, details)


def _charged_bps(result: BacktestResult) -> float:
    """Average cost per side the run charged in its reported period, in bps of traded value,
    measured from its returns (net = gross - cost x turnover): 0 when the code charges none."""
    r = fx.restrict(result)
    turnover = float(daily_turnover(r).sum())
    if turnover == 0:
        return math.nan
    return float(1e4 * (r.gross_returns - r.net_returns).sum() / turnover)


def purge_test(
    strategy: Strategy, prices: pd.DataFrame, embargo_days: int | None = None
) -> DiagnosticResult:
    """FWD_LABEL_OVERLAP: re-run with ``embargo_days`` training rows purged before each
    test boundary (default: the label horizon)."""
    _require(strategy, "embargo_days", "purge_test")
    e = int(strategy.params["HORIZON"]) if embargo_days is None else int(embargo_days)
    return _compare("purge_test", strategy, prices, {"embargo_days": e}, "sharpe")


def time_split_test(strategy: Strategy, prices: pd.DataFrame) -> DiagnosticResult:
    """SHUFFLED_CV: re-run with a time-ordered split. ``before``/``after`` are the two models'
    accuracies on the same test days (the as-written test days after the split date), with a
    Newey-West z (lag = label horizon); the reported accuracies and the Sharpe comparison are
    in ``details``."""
    _require(strategy, "split", "time_split_test")
    h = int(strategy.params["HORIZON"])
    ns_b, ns_a = _signal_ns(strategy, prices), _signal_ns(strategy, prices, split="time")
    label = ns_b["label"]

    def correct(ns):
        pred = ns["prediction"]
        y = label.reindex(pred.index)
        ok = y.notna()
        return (pred[ok] == y[ok]).astype(float)

    acc = fx.paired_accuracy_test(correct(ns_b), correct(ns_a), lag=h)
    sharpe = _compare("time_split_test", strategy, prices, {"split": "time"}, "sharpe")
    before = _run(strategy, prices)
    after = _run(strategy, prices, split="time")
    details = {
        **sharpe["details"],
        "z": _z(acc["z"]),
        "test": acc["test"],
        "test_sharpe": sharpe["details"]["test"],
        "delta_accuracy": acc["delta"],
        "n_common": acc["n_common"],
        "lag": h,
        "z_sharpe": sharpe["details"]["z"],
        "reported_accuracy_before": before.meta["accuracy"],
        "reported_accuracy_after": after.meta["accuracy"],
    }
    return _result(
        "time_split_test", "accuracy_same_days", acc["flawed"], acc["fixed"], AS_WRITTEN, details,
    )  # fmt: skip


def expanding_refit_test(strategy: Strategy, prices: pd.DataFrame) -> DiagnosticResult:
    """FULL_SAMPLE_FIT: re-run with every fitted parameter estimated point-in-time."""
    _require(strategy, "fit_window", "expanding_refit_test")
    return _compare("expanding_refit_test", strategy, prices, {"fit_window": "expanding"}, "sharpe")


def universe_test(
    strategy: Strategy, prices: pd.DataFrame, universe: Sequence[str] | None = None
) -> DiagnosticResult:
    """HINDSIGHT_UNIVERSE: re-run on ``universe`` (default: a same-size universe chosen
    without hindsight, :func:`auditor.universe.reference_universe`)."""
    _require(strategy, "universe", "universe_test")
    ref = reference_universe(strategy.default_knobs["universe"]) if universe is None else universe
    out = _compare("universe_test", strategy, prices, {"universe": list(ref)}, "sharpe")
    out["details"]["universe_before"] = list(strategy.default_knobs["universe"])
    out["details"]["universe_after"] = list(ref)
    return out


def oos_test(
    strategy: Strategy, prices: pd.DataFrame, split_date: str | pd.Timestamp | None = None
) -> DiagnosticResult:
    """IN_SAMPLE_REPORT: choose parameters before ``split_date`` and report after it only
    (default: the strategy's split). ``before`` = the Sharpe as reported, ``after`` = the
    honest out-of-sample Sharpe (two different periods: z from the two-sample test).
    ``details["expected_inflation"]``: how far the best grid point is expected to beat the
    others by luck when the reported period is also the searched one (deflated Sharpe ratio's
    expected maximum, from the grid's own scores; 0 when the strategy does not search). It
    is filled for every searching strategy, clean controls included (it describes the grid,
    not whether the reported period was searched), so it gives a severity only for an item
    that reports the searched period: the labels call the severity rule on flawed items
    only (the dataset checks)."""
    _require(strategy, "oos_start", "oos_test")
    split = (
        strategy.params["SPLIT_DATE"]
        if split_date is None
        else str(pd.Timestamp(split_date).date())
    )
    before = _run(strategy, prices)
    after = _run(strategy, prices, oos_start=split)
    shown, honest = fx.reported_returns(before), fx.reported_returns(after)
    gap = fx.unpaired_sharpe_test(shown, honest)
    if strategy.params.get("OPTIMIZE"):  # the grid search's own scores, flawed or not
        scores = _signal_ns(strategy, prices)["scores"]
        sel = fx.expected_max_sharpe(list(scores.values()))
    else:
        sel = fx.expected_max_sharpe([])
    details = {
        "report_start": str(fx.report_start(before).date()),
        "report_start_after": str(fx.report_start(after).date()),
        "n_days": gap["n_days"],
        "n_days_after": gap["n_days_fixed"],
        "delta_sharpe": gap["delta"],
        "z": _z(gap["z"]),
        "test": gap["test"],
        **sel,
        "selection_adjusted_sharpe": gap["flawed"] - sel["expected_inflation"],
        "rule": "selection",
    }
    return _result("oos_test", "sharpe", gap["flawed"], gap["fixed"], AS_WRITTEN, details)


def truncation_test(strategy: Strategy, prices: pd.DataFrame, n_cuts: int = 8) -> DiagnosticResult:
    """LOOKAHEAD_SHIFT (direct): compute the weights on all data, then again with the prices
    after each cut date removed; any change in the reported weights up to the cut means the
    code used data from after the day it trades. ``before`` = 0 (the reference), ``after`` =
    share of cut dates whose past weights changed; ``details`` has the largest change. Code
    that fails on truncated data (e.g. it names a ticker that was not listed yet) counts as
    changed."""
    weights, _ = strategy.signal(prices)
    start = strategy.report_start()
    dates = weights.loc[start:].index
    if len(dates) < 30:
        raise ValueError("reported period too short for truncation cuts")
    # half the cuts on the days the strategy changed its weights the most (a decision that
    # used later data is most likely to differ there), half spread over the period incl. its
    # first days
    w = weights.loc[start:]
    change = w.diff().abs().max(axis=1).fillna(0.0).to_numpy()
    events = np.flatnonzero(change > 1e-12)
    n_event = min(len(events), n_cuts // 2)
    events = np.sort(events[np.argsort(-change[events], kind="stable")[: 4 * max(n_event, 1)]])
    n_spread = max(n_cuts - n_event - 2, 0)
    pos = {1, 5, *(int(q * (len(dates) - 1)) for q in np.linspace(0.15, 0.9, n_spread))}
    if n_event:
        pos |= {int(events[int(i)]) for i in np.linspace(0, len(events) - 1, n_event)}
    cuts, changed, worst, crashes, errors = [dates[i] for i in sorted(pos)], 0, 0.0, 0, []
    for cut in cuts:
        try:
            part, _ = strategy.signal(prices.loc[:cut], data_cut=cut)
        except (ValueError, KeyError) as e:
            # the code cannot run on the data that existed on the cut date (e.g. it names a
            # ticker that was not listed yet): it depends on later data
            changed, crashes = changed + 1, crashes + 1
            errors.append(f"{cut.date()}: {type(e).__name__}: {str(e)[:120]}")
            continue
        a, b = part.loc[start:cut], weights.loc[start:cut]
        diff = float((a.reindex_like(b) - b).abs().max().max()) if len(a) == len(b) else math.inf
        if not math.isfinite(diff) or diff > 1e-9:
            changed += 1
            worst = max(worst, diff if math.isfinite(diff) else Z_CLIP)
    details = {
        "report_start": str(pd.Timestamp(start).date()),
        "cuts": [str(c.date()) for c in cuts],
        "n_changed": changed,
        "n_crashed": crashes,
        "errors": errors,
        "max_weight_change": worst,
    }
    return _result(
        "truncation_test", "weights_changed_share", 0.0, changed / len(cuts), AS_WRITTEN, details
    )


# ------------------------------------------------------------------ running and severity

DIAGNOSTIC_FUNCTIONS: dict[str, Callable[..., DiagnosticResult]] = {
    f.__name__: f
    for f in (
        shift_test, fill_lag_test, cost_test, purge_test, time_split_test,
        expanding_refit_test, universe_test, oos_test, truncation_test,
    )
}  # fmt: skip
_NEEDS = {
    "purge_test": "embargo_days",
    "time_split_test": "split",
    "expanding_refit_test": "fit_window",
    "universe_test": "universe",
    "oos_test": "oos_start",
}


def applicable(strategy: Strategy) -> list[str]:
    """Diagnostics that make sense for this strategy (those whose knob it has)."""
    k = strategy.default_knobs
    family = getattr(getattr(strategy, "template", None), "family", None)
    return [n for n in DIAGNOSTIC_FUNCTIONS if (_NEEDS.get(n) is None or _NEEDS[n] in k)
            and not (n == "universe_test" and family == "fundamental")]  # fmt: skip


def run_all(strategy: Strategy, prices: pd.DataFrame) -> dict[str, DiagnosticResult]:
    return {n: DIAGNOSTIC_FUNCTIONS[n](strategy, prices) for n in applicable(strategy)}


def effect(result: DiagnosticResult) -> dict[str, Any]:
    """The severity inputs of a diagnostic result, in :mod:`auditor.inject.effects` form."""
    d = result["details"]
    name = result["diagnostic"]
    if name == "cost_test":
        return {"metric": "break_even_bps", "break_even_bps": _num(d["break_even_bps"]),
                "severity": d["severity"]}  # fmt: skip
    if name == "time_split_test":
        return {"metric": "accuracy", "delta": _num(d["delta_accuracy"]), "z": _num(d["z"])}
    if name == "oos_test":
        return {"metric": "sharpe", "rule": "selection", "flawed": _num(result["before"]),
                "expected_inflation": _num(d["expected_inflation"])}  # fmt: skip
    if name == "truncation_test":
        raise ValueError("truncation_test detects look-ahead; it does not measure its size")
    return {"metric": "sharpe", "delta": _num(d["delta_sharpe"]), "z": _num(d["z"])}


def severity(result: DiagnosticResult) -> str:
    """Severity of the flaw a diagnostic targets, from the diagnostic alone (the rule the
    step-5 labels use; :func:`auditor.inject.effects.severity_from_effect`)."""
    return fx.severity_from_effect(effect(result))
