"""Pipeline pieces: tables from extractor examples, injected errors, annual templates on a chosen table."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "extractor")]

import numpy as np
import pandas as pd

from pipeline.inject import inject
from pipeline.strategies import PIPELINE_TEMPLATES, fundamentals_table
from pipeline.tables import facts_table

DAYS = pd.bdate_range("2024-01-01", "2024-12-31")
FACT = lambda c, v, s=None, sc=1000: {"concept": c, "value": v, "scale": sc, "unit": "USD", "period_start": s,
                                      "period_end": "2023-12-31", "period_label": "FY2023", "source_span": f"x | {v}"}
EX = [{"id": "a-income", "prompt": "...", "meta": {"group": "1", "kind": "income",
       "filing": {"form": "10-K", "filed_date": "2024-02-23", "accession": "A"}},
       "target": {"facts": [FACT("NetIncomeLoss", 100, "2023-01-01"), FACT("Revenues", 900, "2023-01-01")]}},
      {"id": "a-cashflow", "prompt": "...", "meta": {"group": "1", "kind": "cashflow",
       "filing": {"form": "10-K", "filed_date": "2024-02-23", "accession": "A"}},
       "target": {"facts": [FACT("NetIncomeLoss", 101, "2023-01-01")]}}]


def test_gold_table_dates_units_and_home_statement():
    t = facts_table(EX, DAYS, {"0000000001": "TST"})
    ni = t[t.concept == "NetIncomeLoss"]
    assert len(ni) == 1 and ni.value.iloc[0] == 100_000           # income statement wins over the cash flow one
    assert ni.available_from.iloc[0] == pd.Timestamp("2024-02-26")  # Fri 23 Feb filed -> Mon 26 Feb
    assert ni.duration_days.iloc[0] == 364 and ni.ticker.iloc[0] == "TST"


def test_model_outputs_and_bad_output():
    out = {"a-income": json.dumps({"facts": [FACT("NetIncomeLoss", 7, "2023-01-01")]}), "a-cashflow": "not json"}
    t = facts_table(EX, DAYS, {}, outputs=out)
    assert t.value.tolist() == [7000] and set(t.source) == {"extractor"}


def test_inject_rates_and_kinds():
    t = pd.DataFrame({"concept": ["Assets"] * 1000, "value": np.ones(1000) * 50.0})
    assert inject(t, 0.0).equals(t)
    for kind, check in [("sign", lambda x: (x.value < 0).mean()), ("missing", lambda x: 1 - len(x) / 1000),
                        ("scale", lambda x: (x.value != 50).mean())]:
        share = check(inject(t, 0.2, kind, seed=1))
        assert 0.15 < share < 0.25, (kind, share)
    assert inject(t, 0.2, "mix", seed=3).equals(inject(t, 0.2, "mix", seed=3))
    assert len(inject(t.assign(concept="Revenues"), 0.5, "missing", concepts=["Assets"])) == 1000


def test_annual_templates_use_annual_facts_and_the_given_table():
    import auditor.templates.base as base
    for t in PIPELINE_TEMPLATES.values():
        code = t.sample(0).render().text
        assert 'between(350, 380)' in code and 'between(80, 100)' not in code
    table = pd.DataFrame({"available_from": pd.to_datetime(["2020-01-02", "2021-01-04"]), "x": [1, 2]})
    with fundamentals_table(table):
        tpl = next(iter(PIPELINE_TEMPLATES.values()))
        assert len(base.template_data(tpl)["fundamentals"]) == 2
        assert len(base.template_data(tpl, cut="2020-06-30")["fundamentals"]) == 1
    assert base.template_data.__name__ == "template_data"          # restored


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
