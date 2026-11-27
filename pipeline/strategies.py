"""Annual fundamental strategies for the pipeline, and running a template instance on a chosen fundamentals table.

The extractor reads 10-Ks, so the pipeline versions of ``quality_roe`` and ``profitability`` rank on the latest fiscal
year (net income / equity, gross profit / assets, from the 10-K: the Fama-French convention of using annual
accounts) instead of the latest quarter; everything else (monthly top-K, dating by ``available_from``, the
PUBLICATION_LAG slot, costs, the engine) is the auditor's template unchanged. They are kept out of
``auditor.templates`` so the auditor's datasets and code hash do not change.
"""
from __future__ import annotations

import dataclasses
from contextlib import contextmanager
from functools import partial

import pandas as pd

import auditor.templates.base as base
from auditor.templates import fundamental as F
from auditor.templates.base import TemplateInstance

QUARTERLY = 'quarterly = facts[facts["duration_days"].between(80, 100)]'
ANNUAL = 'annual = facts[facts["duration_days"].between(350, 380)]'


def _annual(template, name):
    src = template.source
    fn = src.keywords["function"]
    if QUARTERLY not in fn:
        raise RuntimeError("the fundamental template changed: update pipeline.strategies")
    fn = fn.replace(QUARTERLY, ANNUAL).replace("latest_value(quarterly,", "latest_value(annual,")
    return dataclasses.replace(template, name=name,
                               source=partial(src.func, *src.args, **{**src.keywords, "function": fn}))


QUALITY_ROE_ANNUAL = _annual(F.QUALITY_ROE, "quality_roe_annual")
PROFITABILITY_ANNUAL = _annual(F.PROFITABILITY, "profitability_annual")
PIPELINE_TEMPLATES = {t.name: t for t in (QUALITY_ROE_ANNUAL, PROFITABILITY_ANNUAL)}


@contextmanager
def fundamentals_table(table: pd.DataFrame):
    """Serve ``table`` as ``fundamentals`` to template code (also cut by ``available_from`` for truncation tests)."""
    original = base.template_data

    def data(template, cut=None):
        if "fundamentals" not in template.data:
            return {}
        return {"fundamentals": table if cut is None else table[table["available_from"] <= pd.Timestamp(cut)]}

    base.template_data = data
    try:
        yield
    finally:
        base.template_data = original


def instance(template, seed: int, universe, start: str, end: str) -> TemplateInstance:
    """A clean instance of ``template`` (sampled parameters: TOP_K, SMOOTH, fill, cost level, dating form) trading
    ``universe`` from ``start`` to ``end``, with no parameter search (the comparison is about the data)."""
    i = template.sample(seed)
    params = dict(i.params, UNIVERSE=sorted(universe), START=start, END=end, OPTIMIZE=False)
    knobs = dict(i.default_knobs, universe=sorted(universe), oos_start=None)
    return TemplateInstance(template, params, knobs)


def run(inst: TemplateInstance, prices: pd.DataFrame, table: pd.DataFrame, **knobs):
    with fundamentals_table(table):
        return inst.run(prices, **knobs)
