import copy

import pytest
from jsonschema import Draft202012Validator

from auditor.contracts import (
    DIAGNOSTICS,
    FLAW_TYPES,
    SEVERITIES,
    TRUST_GRADES,
    AuditOutputError,
    audit_output_errors,
    load_schema,
    validate_audit_output,
)

FLAWED = {
    "verdict": "flawed",
    "findings": [
        {
            "flaw_type": "SAME_BAR_FILL",
            "line": 42,
            "evidence": {
                "diagnostic": "fill_lag_test",
                "metric": "total_return",
                "before": 1.84,
                "after": 0.07,
                "cost_model": "EDGE-21d-lag1 + fees-v2026.10",
            },
            "severity": "high",
            "explanation": "Orders fill at the close of the bar that generated the signal.",
        },
        {
            "flaw_type": "COSTS_MISSING",
            "line": 50,
            "evidence": {
                "diagnostic": "cost_test",
                "metric": "sharpe",
                "before": 1.9,
                "after": 0.4,
                "cost_model": "EDGE-21d-lag1 + fees-v2026.10",
                "break_even_bps": 3.1,
                "cost_range_bps": [2.0, 6.5],
                "annual_turnover": 48.0,
            },
            "severity": "medium",
            "explanation": "No trading costs; the edge disappears above ~3 bps per side.",
        },
    ],
    "trust_grade": "D",
}
CLEAN = {"verdict": "clean", "findings": [], "trust_grade": "A"}


def test_schema_is_valid_json_schema():
    Draft202012Validator.check_schema(load_schema())


def test_schema_enums_match_python_constants():
    s = load_schema()
    assert tuple(s["$defs"]["finding"]["properties"]["flaw_type"]["enum"]) == FLAW_TYPES
    assert tuple(s["$defs"]["evidence"]["properties"]["diagnostic"]["enum"]) == DIAGNOSTICS
    assert tuple(s["$defs"]["finding"]["properties"]["severity"]["enum"]) == SEVERITIES
    assert tuple(s["properties"]["trust_grade"]["enum"]) == TRUST_GRADES


@pytest.mark.parametrize("obj", [FLAWED, CLEAN])
def test_valid_examples_pass(obj):
    validate_audit_output(obj, n_code_lines=60)


def _mut(fn):
    o = copy.deepcopy(FLAWED)
    fn(o)
    return o


@pytest.mark.parametrize(
    "obj, msg",
    [
        ({"verdict": "clean", "findings": FLAWED["findings"], "trust_grade": "A"}, "clean"),
        ({"verdict": "flawed", "findings": [], "trust_grade": "F"}, "findings is empty"),
        (_mut(lambda o: o["findings"][1]["evidence"].pop("break_even_bps")), "COSTS_MISSING"),
        (_mut(lambda o: o["findings"][1]["evidence"].update(cost_range_bps=[9, 2])), "[low, high]"),
        (_mut(lambda o: o["findings"][0]["evidence"].update(diagnostic="shift_test")), "must cite"),
        (_mut(lambda o: o["findings"][0]["evidence"].update(z=150.0)), "maximum"),
        (_mut(lambda o: o["findings"][0]["evidence"].pop("cost_model")), "cost_model"),
        (_mut(lambda o: o["findings"][0].update(line=0)), "minimum"),
        (_mut(lambda o: o["findings"][0].update(flaw_type="OVERFIT")), "is not one of"),
        (_mut(lambda o: o.update(extra=1)), "Additional properties"),
        (_mut(lambda o: o["findings"].append(copy.deepcopy(o["findings"][0]))), "duplicate"),
    ],
)
def test_contract_violations_are_reported(obj, msg):
    errors = audit_output_errors(obj)
    assert any(msg in e for e in errors), errors
    with pytest.raises(AuditOutputError):
        validate_audit_output(obj)


def test_line_must_be_inside_code():
    assert any("past the end" in e for e in audit_output_errors(FLAWED, n_code_lines=45))


def test_lookahead_may_cite_either_detector():
    for diag in ("shift_test", "truncation_test"):
        o = copy.deepcopy(FLAWED)
        o["findings"][0].update(flaw_type="LOOKAHEAD_SHIFT")
        o["findings"][0]["evidence"].update(diagnostic=diag, z=3.1)
        assert audit_output_errors(o) == []
    o["findings"][0]["evidence"].update(diagnostic="cost_test")
    assert any("must cite shift_test or truncation_test" in e for e in audit_output_errors(o))
