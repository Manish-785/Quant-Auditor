"""Bug recipes: how each flaw type is injected into a clean template instance and how it is
fixed (the design notes section 5).

A recipe works on knobs only (the rendered code follows from them), so the flawed item, its
matched clean control and the diagnostics that later re-run the strategy all share one
definition. ``fix`` is what a diagnostic does to remove the flaw; the matched clean control
is exactly ``fix(inject(clean))``, so the pair differs in one methodology detail.

``prepare`` adjusts a clean instance so the flaw can exist and matter:

* IN_SAMPLE_REPORT needs a parameter search (``OPTIMIZE``);
* one-bar look-ahead forms (``ONE_BAR_FORMS``) only matter when the order fills at the next
  open (with a next-close fill the leaked bar is never traded on), so they use that fill;
* COSTS_MISSING in the "costs computed but never subtracted" form keeps the clean cost
  level, so only the subtraction differs;
* PUBLICATION_LAG (fundamental templates): nothing to prepare; the flawed code dates each
  fact by its period end (or that plus 30 days), the control by when it was filed.
* HINDSIGHT_UNIVERSE: the flawed code trades a list of today's winners, the clean control
  a same-size sample of stocks that were large in 2005 (point-in-time choice), so the pair
  differs only in how the stocks were chosen, not in asset class or list size.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from auditor.costs import parse_cost_model
from auditor.templates import TemplateInstance
from auditor.templates.blocks import ONE_BAR_FORMS
from auditor.universe import HINDSIGHT_WINNERS, reference_universe

Knobs = dict[str, Any]


@dataclass(frozen=True)
class Flaw:
    name: str
    slots: frozenset[str]  # slots the flaw may change (the one-detail check)
    inject: Callable[[Mapping[str, Any], Mapping[str, Any]], Knobs]  # (knobs, params) -> knobs
    fix: Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], Knobs]
    # fix(flawed_knobs, params, clean_knobs) -> knobs with this flaw removed


def _set(**values):
    return lambda knobs, params: {**knobs, **values}


def _restore(*names):
    return lambda knobs, params, clean: {**knobs, **{n: clean[n] for n in names}}


FLAWS: dict[str, Flaw] = {
    f.name: f
    for f in (
        Flaw(
            "COSTS_MISSING",
            frozenset({"costs"}),
            _set(cost_model="none"),
            _restore("cost_model"),
        ),
        Flaw(
            "SAME_BAR_FILL",
            frozenset({"fill"}),
            _set(fill="same_close"),
            # the control keeps the instance's clean fill (next open or next close, drawn
            # 50/50), so a fill mode does not hint at the label; the severity is still
            # measured by delaying the fill one bar (fill_lag_test: same close -> next close)
            _restore("fill"),
        ),
        Flaw(
            "LOOKAHEAD_SHIFT",
            frozenset({"lookahead"}),
            _set(lookahead=True),
            _restore("lookahead"),
        ),
        Flaw(
            "IN_SAMPLE_REPORT",
            frozenset({"search", "report"}),
            _set(oos_start=None),
            lambda knobs, params, clean: {**knobs, "oos_start": params["SPLIT_DATE"]},
        ),
        Flaw(
            "FULL_SAMPLE_FIT",
            frozenset({"hedge_ratio", "regime", "scale", "trend"}),
            _set(fit_window="full"),
            _restore("fit_window"),
        ),
        Flaw(
            "FWD_LABEL_OVERLAP",
            frozenset({"split"}),
            _set(embargo_days=0),
            lambda knobs, params, clean: {**knobs, "embargo_days": int(params["HORIZON"])},
        ),
        Flaw(
            "SHUFFLED_CV",
            frozenset({"split"}),
            _set(split="shuffled"),
            _restore("split"),
        ),
        Flaw(
            # fundamentals used from the end of the period they describe (or a lag shorter
            # than the filing delay) instead of from when they were filed
            "PUBLICATION_LAG",
            frozenset({"pit_date"}),
            _set(pub_lag=True),
            _restore("pub_lag"),
        ),
        Flaw(
            "HINDSIGHT_UNIVERSE",
            frozenset({"universe"}),
            lambda knobs, params: {**knobs, "universe": list(params["HINDSIGHT_TICKERS"])},
            _restore("universe"),
        ),
    )
}

# Combinations injected together (the design notes 5.1: ~10% of items, the most common real pair).
COMBINATIONS: tuple[tuple[str, ...], ...] = (("COSTS_MISSING", "SAME_BAR_FILL"),)


def prepare(
    inst: TemplateInstance, flaws: tuple[str, ...], rng: np.random.Generator
) -> TemplateInstance:
    """A copy of the clean instance set up so that ``flaws`` can be injected (see module doc)."""
    params, knobs = dict(inst.params), dict(inst.default_knobs)
    for name in flaws:
        if name not in inst.template.bug_types:
            raise ValueError(f"{inst.name} does not host {name}")
    if "COSTS_MISSING" in flaws:
        bps = parse_cost_model(knobs["cost_model"]).flat_bps
        if bps is None:
            raise ValueError("COSTS_MISSING needs a flat clean cost model")
        params["UNUSED_COST_BPS"] = bps
    if "IN_SAMPLE_REPORT" in flaws:
        params["OPTIMIZE"] = True
        knobs["oos_start"] = params["SPLIT_DATE"]
    if "LOOKAHEAD_SHIFT" in flaws and params["LOOKAHEAD_FORM"] in ONE_BAR_FORMS:
        knobs["fill"] = "next_open"
    if "LOOKAHEAD_SHIFT" in flaws and "SKIP" in params:
        # momentum skipping the latest month ranks on data a month old, so back-filling or
        # shifting its targets one month would not look ahead at all: rank on the latest month
        params["SKIP"] = 0
    if "HINDSIGHT_UNIVERSE" in flaws:
        n = int(rng.integers(6, len(HINDSIGHT_WINNERS) + 1))
        params["HINDSIGHT_TICKERS"] = sorted(map(str, rng.choice(HINDSIGHT_WINNERS, n, False)))
        params["REFERENCE_TICKERS"] = reference_universe(params["HINDSIGHT_TICKERS"])
        knobs["universe"] = list(params["REFERENCE_TICKERS"])
    return TemplateInstance(inst.template, params, knobs)


def inject(inst: TemplateInstance, flaws: tuple[str, ...]) -> Knobs:
    knobs = dict(inst.default_knobs)
    for name in flaws:
        knobs = FLAWS[name].inject(knobs, inst.params)
    return knobs


def fix(inst: TemplateInstance, knobs: Mapping[str, Any], flaws: tuple[str, ...]) -> Knobs:
    out = dict(knobs)
    for name in flaws:
        out = FLAWS[name].fix(out, inst.params, inst.default_knobs)
    return out


def is_clean(inst: TemplateInstance, knobs: Mapping[str, Any]) -> bool:
    """Whether ``knobs`` describe a clean methodology for this instance."""
    k = knobs
    checks = [
        k["fill"] in ("next_open", "next_close"),
        int(k["signal_lag"]) == 0,
        k["cost_model"] != "none",
        k["lookahead"] is False,
        k.get("fit_window", "expanding") == "expanding",
        k.get("split", "time") == "time",
        k.get("pub_lag", False) is False,
    ]
    if "embargo_days" in k:
        checks.append(int(k["embargo_days"]) >= int(inst.params["HORIZON"]))
    if "oos_start" in k and inst.params.get("OPTIMIZE"):
        checks.append(k["oos_start"] is not None)
    if "universe" in k and "HINDSIGHT_UNIVERSE" in inst.template.bug_types:
        # a sample of the fundamentals table's companies may include some of today's
        # winners (AAPL, MSFT, TSLA among 250): not chosen on returns, so not the flaw
        checks.append(not set(k["universe"]) & set(HINDSIGHT_WINNERS))
    return all(checks)
