"""Does the auditor's evidence for PUBLICATION_LAG change when the strategy runs on extracted facts?

For a pipeline strategy (annual quality_roe / profitability on the pipeline's companies) the same flawed / clean pair
(the flawed code dates each fact by its period end, the control by when it was filed) is built on each fundamentals
table with the auditor's own machinery (`auditor.inject.pairs.make_pair`): the measured effect of the lag (paired
Sharpe test against the true fix) and its severity label, and the truncation test on both items (the auditor's tool
that shows the lag: decisions change when later data is cut). The code is identical across tables, so any difference
comes from the data.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from pipeline.strategies import PIPELINE_TEMPLATES, fundamentals_table


def restricted(template, universe, start, end):
    """``template`` whose sampled instances trade ``universe`` from ``start`` to ``end``."""
    sample = template.sample_params

    def params(rng, data_start, data_end):
        p = sample(rng, data_start, data_end)
        p.update(UNIVERSE=sorted(universe), START=start, END=end)
        if p.get("OPTIMIZE"):
            p["SPLIT_DATE"] = f"{int(start[:4]) + 4}-01-01"
        return p

    return dataclasses.replace(template, sample_params=params)


def lag_pair(template, seed, prices, table, n_cuts=8):
    """-> dict: severity, effect (delta Sharpe flawed - fixed, z), truncation test on flawed and control, or the
    reason the pair was degenerate."""
    from auditor import diagnostics as dg
    from auditor.inject.pairs import make_pair
    from auditor.templates import TemplateInstance

    with fundamentals_table(table):
        try:
            p = make_pair(template, ("PUBLICATION_LAG",), seed, prices, evidence=False)
        except Exception as e:                       # degenerate instance (too few trades) or data gap
            return {"error": type(e).__name__ + ": " + str(e)[:120]}
        f = p.findings[0]
        out = {"severity": f.severity, "delta": f.effect.get("delta"), "z": f.effect.get("z"),
               "lag_form": p.variant.get("lag_form"), "pit_form": p.variant.get("pit_form")}
        for role, knobs in (("flawed", p.flawed_knobs), ("control", p.control_knobs)):
            r = dg.truncation_test(TemplateInstance(template, p.params, knobs), prices, n_cuts=n_cuts)
            out[f"trunc_{role}"] = float(r["after"])
    return out
