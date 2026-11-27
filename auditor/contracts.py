"""Constants and validation for the auditor's shared contract (the design notes section 6, v3).

The JSON Schema in ``schemas/auditor_v3.json`` is used for constrained decoding, so it only
uses simple features (enums, required keys, no if/then). Rules a decoder cannot enforce live
in :func:`validate_audit_output`. A test keeps the schema's enums equal to the constants here.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

CONTRACT_VERSION = 3
SCHEMA_PATH = Path(__file__).resolve().parents[1] / "schemas" / f"auditor_v{CONTRACT_VERSION}.json"

# Bug taxonomy (section 5) -> the diagnostic that exposes it (section 6.1).
FLAW_TO_DIAGNOSTIC: dict[str, str] = {
    "COSTS_MISSING": "cost_test",
    "SAME_BAR_FILL": "fill_lag_test",
    "LOOKAHEAD_SHIFT": "shift_test",
    "FWD_LABEL_OVERLAP": "purge_test",
    "SHUFFLED_CV": "time_split_test",
    "FULL_SAMPLE_FIT": "expanding_refit_test",
    "HINDSIGHT_UNIVERSE": "universe_test",
    "IN_SAMPLE_REPORT": "oos_test",
    # the pipeline flaw (auditor/templates/fundamental.py), in the contract since 2026-10-27
    # (traj-v5): fundamentals used before they were filed; shown by truncation
    "PUBLICATION_LAG": "truncation_test",
}
FLAW_TYPES: tuple[str, ...] = tuple(FLAW_TO_DIAGNOSTIC)
# flaw types generated but not (yet) in the auditor's contract: none at the moment
CANDIDATE_FLAW_TYPES: tuple[str, ...] = ()
GENERATED_FLAW_TYPES: tuple[str, ...] = (*FLAW_TYPES, *CANDIDATE_FLAW_TYPES)
# v3: evidence may cite any of these; look-ahead also has a direct detector
FLAW_DIAGNOSTICS: dict[str, tuple[str, ...]] = {
    **{f: (d,) for f, d in FLAW_TO_DIAGNOSTIC.items()},
    "LOOKAHEAD_SHIFT": ("shift_test", "truncation_test"),
}
DIAGNOSTICS: tuple[str, ...] = tuple(dict.fromkeys((*FLAW_TO_DIAGNOSTIC.values(), "truncation_test")))
VERDICTS = ("flawed", "clean")
SEVERITIES = ("high", "medium", "low")
TRUST_GRADES = ("A", "B", "C", "D", "F")
COST_EVIDENCE_KEYS = ("break_even_bps", "cost_range_bps", "annual_turnover")
NO_COST_MODEL = "none"


@lru_cache(maxsize=1)
def load_schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


class AuditOutputError(ValueError):
    """Raised when an auditor output breaks the contract. ``errors`` lists every problem."""

    def __init__(self, errors: list[str]):
        super().__init__("; ".join(errors))
        self.errors = errors


def audit_output_errors(obj: Any, n_code_lines: int | None = None) -> list[str]:
    """Return all contract violations (empty list = valid).

    Args:
        obj: parsed auditor output.
        n_code_lines: if given, every ``line`` must be within the audited code.
    """
    validator = Draft202012Validator(load_schema())
    errors = [
        f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
        for e in sorted(validator.iter_errors(obj), key=lambda e: list(e.absolute_path))
    ]
    if errors:  # semantic checks assume the shape is right
        return errors

    findings = obj["findings"]
    if obj["verdict"] == "clean" and findings:
        errors.append("verdict is 'clean' but findings is not empty")
    if obj["verdict"] == "flawed" and not findings:
        errors.append("verdict is 'flawed' but findings is empty")

    seen: set[tuple[str, int]] = set()
    for i, f in enumerate(findings):
        where = f"findings/{i}"
        ev = f["evidence"]
        allowed = FLAW_DIAGNOSTICS[f["flaw_type"]]
        if ev["diagnostic"] not in allowed:
            errors.append(
                f"{where}: {f['flaw_type']} must cite {' or '.join(allowed)}, "
                f"not {ev['diagnostic']}"
            )
        if f["flaw_type"] == "COSTS_MISSING":
            missing = [k for k in COST_EVIDENCE_KEYS if k not in ev]
            if missing:
                errors.append(f"{where}: COSTS_MISSING evidence needs {missing}")
            elif ev["cost_range_bps"][0] > ev["cost_range_bps"][1]:
                errors.append(f"{where}: cost_range_bps must be [low, high]")
        if n_code_lines is not None and f["line"] > n_code_lines:
            errors.append(f"{where}: line {f['line']} is past the end of the code ({n_code_lines})")
        key = (f["flaw_type"], f["line"])
        if key in seen:
            errors.append(f"{where}: duplicate finding {key}")
        seen.add(key)
    return errors


def validate_audit_output(obj: Any, n_code_lines: int | None = None) -> None:
    errors = audit_output_errors(obj, n_code_lines)
    if errors:
        raise AuditOutputError(errors)
