"""Baselines that need no model (the design notes section 9): the trained auditor must beat them.

* :func:`always_clean`: says every backtest is clean (accuracy = share of clean items, no
  false alarms, detects nothing).
* :func:`evidence_rule`: reads only the diagnostics, never the code: flawed if the
  truncation test fires (look-ahead), the code charges no cost (costs missing), or a
  diagnostic that only fixes one detail changes the result (purge, time split, expanding
  refit, and out-of-sample for strategies that searched parameters). It names the flaw type
  of the diagnostic that fired; it cannot locate lines (it cites line 1) and it calls every
  finding "medium". The rule of :func:`auditor.inject.checks.evidence_baseline`, as full
  auditor outputs (a cost finding also needs a break-even in the prompt, for valid evidence).
"""

from __future__ import annotations

from typing import Any

from auditor.contracts import COST_EVIDENCE_KEYS
from auditor.sft.format import trust_grade
from auditor.sft.score import prompt_diagnostics

RULE_FLAWS = {
    "purge_test": "FWD_LABEL_OVERLAP",
    "time_split_test": "SHUFFLED_CV",
    "expanding_refit_test": "FULL_SAMPLE_FIT",
    "oos_test": "IN_SAMPLE_REPORT",
}


def always_clean(example: dict[str, Any]) -> dict[str, Any]:
    return {"verdict": "clean", "findings": [], "trust_grade": "A"}


def _finding(flaw: str, name: str, d: dict[str, Any]) -> dict[str, Any]:
    ev = {"diagnostic": name, **{k: d[k] for k in ("metric", "before", "after", "cost_model")}}
    if flaw == "COSTS_MISSING":
        ev.update({k: d[k] for k in COST_EVIDENCE_KEYS})
    return {"flaw_type": flaw, "line": 1, "evidence": ev, "severity": "medium",
            "explanation": f"{name} changes the result."}  # fmt: skip


def evidence_rule(example: dict[str, Any]) -> dict[str, Any]:
    diags = prompt_diagnostics(example["prompt"])
    findings = []
    t = diags.get("truncation_test")
    if t and t["after"]:
        findings.append(_finding("LOOKAHEAD_SHIFT", "truncation_test", t))
    c = diags.get("cost_test")
    if c and c.get("cost_charged_bps") == 0 and c.get("break_even_bps") is not None:
        findings.append(_finding("COSTS_MISSING", "cost_test", c))
    for name, flaw in RULE_FLAWS.items():
        d = diags.get(name)
        if name == "oos_test" and d and not d.get("n_trials"):
            continue  # nothing searched: reporting from another date is not a flaw
        if d and d["before"] is not None and d["after"] is not None and d["before"] != d["after"]:
            findings.append(_finding(flaw, name, d))
    return {
        "verdict": "flawed" if findings else "clean",
        "findings": findings,
        "trust_grade": trust_grade([f["severity"] for f in findings]),
    }


BASELINES = {"always_clean": always_clean, "evidence_rule": evidence_rule}
