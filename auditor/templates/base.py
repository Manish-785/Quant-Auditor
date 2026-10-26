"""Strategy templates: one source gives both the readable code and the runnable twin.

A template is notebook-style Python with ``${PARAM}`` placeholders and ``#@slot NAME`` lines.
Rendering fills both in and records the line span of every slot, so a bug injected into a
slot (week 1, step 5) has an exact line label. The rendered code has three cells:

* setup + ``# %% signal`` (+ an optional ``# %% parameter search``): loads ``close``/``open_``
  from ``prices`` and computes ``weights``, the portfolio decided at each day's close (Series
  for one asset, DataFrame for many);
* ``# %% backtest``: turns ``weights`` into ``gross_returns`` / ``net_returns`` in plain pandas
  (fill timing and costs are slots);
* ``# %% report``: prints summary statistics of the reported period.

The **reported period** starts at ``report_start`` (recorded in the twin's ``meta``): the
search split ``oos_start`` for instances with a parameter search, the test period for ML
templates, else ``START``. Metrics that judge a strategy use only the reported period.

The **twin** (:meth:`TemplateInstance.run`) executes the code only up to ``# %% backtest`` and
hands ``weights`` to :func:`auditor.engine.backtest`, with fill timing, signal lag and costs
taken from the knobs. Signal logic therefore exists once; diagnostics change a knob, which
re-renders the affected slot and re-runs.

Holding convention: the twin rebalances on days the decided weights change and lets positions
drift in between (``rebalance="on_change"``, the default), as a trader holding shares would,
but trades back to the decided weights whenever any weight drifts more than ``DRIFT_BAND``
from them (so a held short cannot grow without limit). The pandas backtest cell instead
assumes constant weights every day (the usual vectorized shortcut), so its returns differ from
the twin's by small drift terms. With ``rebalance="daily"`` the twin trades back to the
weights every day; gross returns then match the code exactly for close fills (and up to an
overnight x intraday cross term for ``next_open``), which ``auditor/tests/test_templates.py``
uses to check fill timing.

Slot texts never contain comments: a comment that only appears in clean (or flawed) variants
would leak the label to the model.
"""

from __future__ import annotations

import contextlib
import io
import re
import string
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from auditor.costs import cost_per_side, fee_fn_for, flat_cost_model
from auditor.engine import backtest
from auditor.templates.blocks import COST_STYLES, NO_COST_FORMS
from auditor.types import FILL_MODES, BacktestResult
from auditor.universe import DATA_END, DATA_START

SIGNAL_MARKER = "# %% signal"
BACKTEST_MARKER = "# %% backtest"
REPORT_MARKER = "# %% report"
COMMON_KNOBS = ("fill", "signal_lag", "cost_model", "lookahead")
CLEAN_FILLS = ("next_open", "next_close")
CLEAN_COST_BPS = (2, 5, 10)
DEFAULT_CAPITAL = 100_000.0  # an individual analyst's account; fixed fees depend on order size
DRIFT_BAND = 0.10  # absolute weight deviation that triggers a rebalance back to target
_SLOT_LINE = re.compile(r"^(\s*)#@slot (\w+)\s*$")

SlotFn = Callable[[Mapping[str, Any], Mapping[str, Any]], str]


@dataclass(frozen=True)
class RenderedCode:
    text: str
    slot_lines: dict[str, tuple[int, int]]  # slot -> (first, last) line, 1-based, inclusive

    @property
    def n_lines(self) -> int:
        return len(self.text.splitlines())

    def lines_of(self, slot: str) -> list[str]:
        first, last = self.slot_lines[slot]
        return self.text.splitlines()[first - 1 : last]


def _fmt(value: Any) -> str:
    if isinstance(value, list | tuple):
        return repr(list(value))
    if isinstance(value, float):
        return repr(value)
    return str(value)


def render_source(
    source: str, params: Mapping[str, Any], slots: Mapping[str, SlotFn], knobs: Mapping[str, Any]
) -> RenderedCode:
    text = string.Template(source).substitute({k: _fmt(v) for k, v in params.items()})
    out: list[str] = []
    spans: dict[str, tuple[int, int]] = {}
    for line in text.splitlines():
        m = _SLOT_LINE.match(line)
        if not m:
            out.append(line)
            continue
        indent, name = m.groups()
        body = textwrap.dedent(slots[name](params, knobs)).strip("\n")
        if not body:
            raise ValueError(f"slot {name!r} rendered empty")
        if "#" in body:
            raise ValueError(f"slot {name!r} contains a comment; slot texts must not")
        start = len(out) + 1
        out.extend(indent + b if b.strip() else "" for b in body.splitlines())
        spans[name] = (start, len(out))
    return RenderedCode("\n".join(out).rstrip() + "\n", spans)


def execute(
    code: str,
    prices: pd.DataFrame,
    until: str | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run rendered strategy code with ``prices`` (and ``extra``, e.g. ``fundamentals``) in
    scope; return its namespace.

    ``until`` cuts the code at a cell marker (the twin stops before ``# %% backtest``).
    Output from ``print`` is swallowed. Runs in-process: only for code we generated ourselves
    (untrusted code goes through the sandbox, week 1 step 6).
    """
    if until is not None:
        if until not in code:
            raise ValueError(f"marker {until!r} not in code")
        code = code.split(until)[0]
    ns: dict[str, Any] = {**(extra or {}), "prices": prices, "__name__": "__strategy__"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(compile(code, "<strategy>", "exec"), ns)  # noqa: S102
    return ns


def slice_prices(
    prices: pd.DataFrame, tickers: Sequence[str], start: str, end: str
) -> pd.DataFrame:
    tick = prices.index.get_level_values("ticker")
    dates = prices.index.get_level_values("date")
    mask = tick.isin(list(tickers)) & (dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))
    return prices.loc[mask]


def random_period(
    rng: np.random.Generator, min_years: int, data_start: str, data_end: str
) -> tuple[str, str]:
    """A random [START, END] of at least ``min_years`` whole years inside the data range."""
    y0, y1 = pd.Timestamp(data_start).year + 1, pd.Timestamp(data_end).year - 1
    if y1 - y0 + 1 < min_years:
        raise ValueError(f"data range too short for {min_years} years")
    start_year = int(rng.integers(y0, y1 - min_years + 2))
    end_year = int(rng.integers(start_year + min_years - 1, y1 + 1))
    return f"{start_year}-01-01", f"{end_year}-12-31"


def _start(params: Mapping[str, Any], knobs: Mapping[str, Any]) -> str:
    return knobs.get("oos_start") or params["START"]


OPTIMIZE_SHARE = 0.3  # share of non-ML instances that pick parameters by a grid search


def split_year(rng: np.random.Generator, start: str, end: str) -> str:
    """A search/report split on a year boundary: at least 3 years (and >= 40% of the period)
    before it, at least 2 years after it."""
    y0, y1 = pd.Timestamp(start).year, pd.Timestamp(end).year
    n = y1 - y0 + 1
    lo, hi = y0 + max(3, int(np.ceil(0.4 * n))), min(y1 - 1, y0 + int(np.floor(0.7 * n)))
    if hi < lo:
        raise ValueError(f"period {start}..{end} too short for a search split")
    return f"{int(rng.integers(lo, hi + 1))}-01-01"


def style_params(
    rng: np.random.Generator,
    lookahead_forms: Sequence[str],
    period: tuple[str, str] | None = None,
) -> dict[str, Any]:
    """Parameters every template shares: the cost-code style, the form missing costs take
    when injected, the look-ahead form when injected, and (given the backtest ``period``)
    whether parameters come from a grid search and where its split is."""
    style = str(rng.choice(COST_STYLES))
    out: dict[str, Any] = {
        "COST_STYLE": style,
        "NO_COST_FORM": str(rng.choice(NO_COST_FORMS[style])),
        "UNUSED_COST_BPS": int(rng.choice(CLEAN_COST_BPS)),
        "LOOKAHEAD_FORM": str(rng.choice(list(lookahead_forms))),
    }
    if period is not None:
        out["OPTIMIZE"] = bool(rng.random() < OPTIMIZE_SHARE)
        out["SPLIT_DATE"] = split_year(rng, *period)
    return out


def search_knob(params: Mapping[str, Any]) -> dict[str, Any]:
    """Clean default of ``oos_start``: the search split if the instance searches, else None."""
    return {"oos_start": params["SPLIT_DATE"] if params.get("OPTIMIZE") else None}


def template_data(template: Template, cut: Any = None) -> dict[str, Any]:
    """The inputs besides ``prices`` that ``template``'s code reads: whole tables, or with
    ``cut`` only what was public by that date (fundamentals: ``available_from <= cut``), as
    the sandbox serves them to the truncation test."""
    out: dict[str, Any] = {}
    if "fundamentals" in template.data:
        from auditor.fundamentals import load_fundamentals

        f = load_fundamentals()
        out["fundamentals"] = f if cut is None else f[f["available_from"] <= pd.Timestamp(cut)]
    return out


@dataclass(frozen=True)
class Template:
    """A strategy template. ``source`` is the template text, or a function of the parameters
    that builds it (e.g. with or without a parameter-search cell). ``family_knobs(params)``
    gives the clean defaults of the family-specific knobs; ``tickers(params, knobs)`` the
    assets the twin trades; ``report_start(params, knobs)`` the first reported date."""

    name: str
    family: str
    source: str | Callable[[Mapping[str, Any]], str]
    slots: Mapping[str, SlotFn]
    sample_params: Callable[[np.random.Generator, str, str], dict[str, Any]]
    family_knobs: Callable[[Mapping[str, Any]], dict[str, Any]]
    tickers: Callable[[Mapping[str, Any], Mapping[str, Any]], list[str]]
    bug_types: tuple[str, ...]
    report_start: Callable[[Mapping[str, Any], Mapping[str, Any]], str] = _start
    code_style: str = "pandas"  # "pandas" (vectorised backtest cell) or "library" (backtesting.py)
    data: tuple[str, ...] = ()  # inputs besides ``prices`` the code reads ("fundamentals")

    def source_for(self, params: Mapping[str, Any]) -> str:
        return self.source(params) if callable(self.source) else self.source

    @property
    def knob_names(self) -> tuple[str, ...]:
        return COMMON_KNOBS + tuple(self.family_knobs(self._example_params()))

    def _example_params(self) -> dict[str, Any]:
        return self.sample_params(np.random.default_rng(0), DATA_START, DATA_END)

    def sample(
        self,
        rng: np.random.Generator | int,
        data_start: str = DATA_START,
        data_end: str = DATA_END,
    ) -> TemplateInstance:
        """A random clean instance (parameters, dates, fill timing and cost level vary)."""
        rng = np.random.default_rng(rng)
        params = self.sample_params(rng, data_start, data_end)
        knobs = {
            "fill": str(rng.choice(CLEAN_FILLS)),
            "signal_lag": 0,
            "cost_model": flat_cost_model(int(rng.choice(CLEAN_COST_BPS))),
            "lookahead": False,
            **self.family_knobs(params),
        }
        return TemplateInstance(self, params, knobs)


@dataclass
class TemplateInstance:
    """One concrete strategy (implements :class:`auditor.types.Strategy`)."""

    template: Template
    params: dict[str, Any]
    default_knobs: dict[str, Any]
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    @property
    def name(self) -> str:
        return self.template.name

    def knobs(self, **overrides: Any) -> dict[str, Any]:
        unknown = set(overrides) - set(self.default_knobs)
        if unknown:
            raise TypeError(f"{self.name} does not accept knobs {sorted(unknown)}")
        k = {**self.default_knobs, **overrides}
        if k["fill"] not in FILL_MODES:
            raise ValueError(f"fill must be one of {FILL_MODES}")
        return k

    def render(self, **knobs: Any) -> RenderedCode:
        return render_source(
            self.template.source_for(self.params),
            self.params,
            self.template.slots,
            self.knobs(**knobs),
        )

    def report_start(self, **knobs: Any) -> pd.Timestamp:
        return pd.Timestamp(self.template.report_start(self.params, self.knobs(**knobs)))

    def signal(
        self, prices: pd.DataFrame, data_cut: Any = None, **knobs: Any
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Execute the code up to ``# %% backtest``: the target weights and the namespace.
        ``data_cut``: other inputs (fundamentals) only as public on that date."""
        k = self.knobs(**knobs)
        ns = execute(self.render(**k).text, prices, until=BACKTEST_MARKER,
                     extra=template_data(self.template, data_cut))  # fmt: skip
        weights = ns["weights"]
        if isinstance(weights, pd.Series):
            weights = weights.to_frame(self.template.tickers(self.params, k)[0])
        return weights.astype(float), ns

    def run(
        self,
        prices: pd.DataFrame,
        rebalance: str = "on_change",
        initial_capital: float = DEFAULT_CAPITAL,
        **knobs: Any,
    ) -> BacktestResult:
        k = self.knobs(**knobs)
        weights, ns = self.signal(prices, **k)
        if rebalance == "on_change":
            same = weights.diff().abs().max(axis=1) <= 1e-12
            same.iloc[0] = False
            weights = weights.mask(same)
        elif rebalance != "daily":
            raise ValueError("rebalance must be 'on_change' or 'daily'")
        tickers = self.template.tickers(self.params, k)
        px = slice_prices(prices, tickers, self.params["START"], self.params["END"])
        # spread estimates use each asset's full history (point-in-time, lagged), so they
        # exist from the backtest's first day
        traded = prices[prices.index.get_level_values("ticker").isin(tickers)]
        meta = {
            "template": self.name,
            "family": self.template.family,
            "params": dict(self.params),
            "knobs": dict(k),
            "rebalance": rebalance,
            "report_start": str(self.template.report_start(self.params, k)),
        }
        if "accuracy" in ns:
            meta["accuracy"] = float(ns["accuracy"])
            meta["n_scored"] = int(len(ns["scored"]))
        return backtest(
            weights,
            px,
            fill=k["fill"],
            signal_lag=int(k["signal_lag"]),
            cost_per_side=cost_per_side(k["cost_model"], traded),
            fee_fn=fee_fn_for(k["cost_model"], traded),
            initial_capital=initial_capital,
            cost_model=k["cost_model"],
            drift_band=DRIFT_BAND if rebalance == "on_change" else None,
            meta=meta,
        )
