"""Multi-turn audit environment (the design notes section 6.5).

An episode: the auditor gets the code (numbered lines) and what it printed, then calls tools
(:mod:`auditor.env.tools`) one at a time and ends by calling ``submit_audit`` with its
verdict. Tools are described in the OpenAI / Qwen function-calling format (:data:`TOOL_SPECS`),
so the same loop serves a prompted model behind any OpenAI-compatible server (vLLM on
Kaggle), the scripted teacher (:mod:`auditor.env.teacher`) and GRPO rollouts.

Every tool call costs ``call_cost`` reward (efficient investigation); after ``max_calls``
calls only ``submit_audit`` is accepted. Observations are JSON strings. The final answer is
checked against the draft output format ``schemas/auditor_v4_draft.json`` (evidence cites
the tool call it comes from).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from auditor.contracts import FLAW_TYPES, SEVERITIES, TRUST_GRADES
from auditor.env import tools as T
from auditor.sft.format import numbered, trust_grade

MAX_EXPLANATION = 400

TOOL_NAMES = ("truncation_test", "patch_and_run", "positions_test")
FINAL = "submit_audit"

SYSTEM_PROMPT = """You audit trading backtests for methodology flaws. You see the code (with \
line numbers) and what it printed. Investigate with tools, one call at a time, then call \
submit_audit. Tools run the code for real on market data; every call has a small cost, so \
call a tool only when its answer can change your verdict.

Flaw types: COSTS_MISSING (no trading costs, or defined but not applied), SAME_BAR_FILL \
(orders filled at the close of the bar that produced the signal), LOOKAHEAD_SHIFT (the \
signal uses data from after the decision), FWD_LABEL_OVERLAP (forward-looking labels overlap \
the train/test boundary), SHUFFLED_CV (a shuffled train/test split on time series), \
FULL_SAMPLE_FIT (parameters, scalers or models fitted on the full sample), \
HINDSIGHT_UNIVERSE (assets chosen with hindsight, e.g. today's winners), IN_SAMPLE_REPORT \
(parameters chosen on the data the result is reported on), PUBLICATION_LAG (fundamental data \
used before it was filed, e.g. dated by the end of the period it describes).

Severity says how much the flaw overstates the result, measured on the reported period. \
For a change in Sharpe ratio (flawed minus fixed): low if z < 2 or the change is below 0.1, \
high if it is 0.5 or more, else medium. For missing costs: high if the break-even cost per \
side is below the realistic cost range, medium inside it, low above it or if the strategy \
loses money before costs. A shuffled split: by the change in accuracy (low below 2 \
percentage points, high from 5). Parameters chosen on the reported data: no tool measures \
the inflation; a grid search usually overstates Sharpe by 0.1 to 0.5 (medium). An effect \
that makes the result look worse is low. \
trust_grade: A clean, B only low findings, C one medium, D two or more medium, F any \
high (an "unknown" severity counts as medium). A finding's evidence cites the tool call \
that supports it (its number, counting from 1), or 0 when the code alone shows the flaw \
(then severity may be "unknown": nothing was measured). Every number you state must come \
from a tool result, the printed output or the code. Some code cannot be run here (missing \
data or libraries): then audit it by reading."""


def _fn(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": properties, "required": required,
                       "additionalProperties": False}}}  # fmt: skip


TOOL_SPECS = [
    _fn("truncation_test",
        "Re-run the code with the market data cut at four dates (spread over the period the "
        "strategy holds positions) and list every time series whose values on or before a "
        "cut date change, with the first date that changes: those were computed from later "
        "data (look-ahead, full-sample fits, centred windows, backfilling). decision_changed "
        "lists the changed series that hold positions or signals; forward-looking labels "
        "change by construction.",
        {"start": {"type": "string", "description": "test only the reported period, from "
                   "this date (YYYY-MM-DD): cuts fall after it and only values from it on are "
                   "compared, so earlier data used before the report (e.g. a parameter search) "
                   "is not counted"}}, []),
    _fn("patch_and_run",
        "Replace lines of the code, re-run it, and compare what it prints (and, when the code "
        "keeps a returns series, the change in Sharpe ratio with its z-score). Use it to test "
        "a suspected flaw by fixing it.",
        {"edits": {"type": "array", "items": {"type": "object", "properties": {
            "line": {"type": "integer", "minimum": 1},
            "new": {"type": "string", "description": "replacement text; may hold several "
                    "lines; empty deletes the line"}},
            "required": ["line", "new"], "additionalProperties": False},
            "minItems": 1, "maxItems": 20}}, ["edits"]),
    _fn("positions_test",
        "Evaluate the strategy's positions independently of the code's own accounting: name "
        "the variable holding what the strategy wants to hold after each daily close (a "
        "Series for one symbol, or a DataFrame with one column per symbol). Runs them "
        "without costs and returns Sharpe if filled at the decision's own close and at the "
        "next close, annual turnover, the break-even cost per side (bps, next-close fill) "
        "and the realistic cost per side of those trades (spread plus fees, bps).",
        {"variable": {"type": "string"},
         "symbol": {"type": "string", "description": "needed when the variable is a Series"},
         "start": {"type": "string", "description": "evaluate from this date (YYYY-MM-DD), "
                   "e.g. the start of the reported period"}},
        ["variable"]),
    _fn(FINAL, "Submit the audit (ends the episode).", {
        "verdict": {"enum": ["flawed", "clean"]},
        "findings": {"type": "array", "maxItems": 8, "items": {"type": "object", "properties": {
            "flaw_type": {"enum": list(FLAW_TYPES)},
            "line": {"type": "integer", "minimum": 1},
            "severity": {"enum": [*SEVERITIES, "unknown"]},
            "evidence_call": {"type": "integer", "minimum": 0,
                              "description": "the tool call supporting it; 0 = the code alone"},
            "explanation": {"type": "string", "maxLength": MAX_EXPLANATION}},
            "required": ["flaw_type", "line", "severity", "evidence_call", "explanation"],
            "additionalProperties": False}},
        "trust_grade": {"enum": list(TRUST_GRADES)}},
        ["verdict", "findings", "trust_grade"]),
]  # fmt: skip


def user_message(case: T.Case, first_run: dict[str, Any]) -> str:
    printed = first_run.get("printed") or "(nothing)"
    if first_run["status"] == "unavailable":
        status = (
            "\nThe code could not be run here (missing data or libraries); tools are unavailable."
        )
    elif first_run["status"] != "ok":
        status = f"\nThe run failed: {first_run.get('error')}"
    else:
        status = ""
    names = ", ".join(f"{v['name']} ({v['type']})" for v in first_run.get("variables", []))
    return (
        f"Audit this backtest.\n\nCode:\n```python\n{numbered(case.code)}\n```\n\n"
        f"It printed:\n```\n{printed}\n```{status}\n\nVariables after the run: {names or 'none'}"
    )


def answer_errors(answer: Any, n_lines: int, n_calls: int) -> list[str]:
    """Problems with a submit_audit answer (empty = valid). The trust grade is not checked:
    it follows from the severities by a fixed rule, so the environment sets it
    (:func:`grade_of`) instead of rejecting an answer over it. A line outside the code is
    not an error either (:func:`unplaced_lines`): a flaw can be an absence with no line of
    its own (a notebook with no cost code at all), and rejecting the answer over it threw
    away correct verdicts (5 of the 29 audited notebooks, 2026-10-24)."""
    if not isinstance(answer, dict):
        return ["answer is not an object"]
    errors = []
    if answer.get("verdict") not in ("flawed", "clean"):
        errors.append("verdict must be 'flawed' or 'clean'")
    findings = answer.get("findings")
    if not isinstance(findings, list):
        return [*errors, "findings must be a list"]
    if (answer.get("verdict") == "clean") != (len(findings) == 0):
        errors.append("a clean verdict has no findings and a flawed one has some")
    for i, f in enumerate(findings):
        if not isinstance(f, dict):
            errors.append(f"finding {i} is not an object")
            continue
        if f.get("flaw_type") not in FLAW_TYPES:
            errors.append(f"finding {i}: unknown flaw_type")
        line, call = f.get("line"), f.get("evidence_call")
        if f.get("severity") not in (*SEVERITIES, "unknown"):
            errors.append(f"finding {i}: bad severity")
        elif f.get("severity") == "unknown" and call != 0:
            errors.append(f"finding {i}: severity 'unknown' only for evidence from the code alone")
        if line is not None and not _int(line):
            errors.append(f"finding {i}: line must be a line number")
        if not (_int(call) and 0 <= call <= n_calls):
            errors.append(f"finding {i}: evidence_call must be 0 (the code) or one of the "
                          f"{n_calls} calls")  # fmt: skip
        if not isinstance(f.get("explanation"), str) or not f["explanation"].strip():
            errors.append(f"finding {i}: explanation missing")
        elif len(f["explanation"]) > MAX_EXPLANATION:
            errors.append(f"finding {i}: explanation longer than {MAX_EXPLANATION} characters")
        extra = set(f) - {"flaw_type", "line", "severity", "evidence_call", "explanation"}
        if extra:
            errors.append(f"finding {i}: unexpected fields {sorted(extra)}")
    extra = set(answer) - {"verdict", "findings", "trust_grade"}
    if extra:
        errors.append(f"unexpected fields {sorted(extra)}")
    return errors


def unplaced_lines(answer: dict[str, Any], n_lines: int) -> tuple[dict[str, Any], list[int]]:
    """The answer with every finding's line outside the code set to ``None`` (no line: it
    never counts as a correct line), and the indexes of those findings."""
    findings, moved = [], []
    for i, f in enumerate(answer["findings"]):
        line = f.get("line")
        if not (_int(line) and 1 <= line <= n_lines):
            f = {**f, "line": None}
            moved.append(i)
        findings.append(f)
    return {**answer, "findings": findings}, moved


def grade_of(answer: dict[str, Any]) -> str:
    """The trust grade the rule gives an answer's severities ("unknown" counts as medium)."""
    sev = [f["severity"] for f in answer["findings"]]
    return trust_grade(["medium" if s == "unknown" else s for s in sev])


def _int(x: Any) -> bool:
    return isinstance(x, int) and not isinstance(x, bool)


def argument_errors(name: str, arguments: dict[str, Any]) -> str | None:
    """Names the arguments a tool does not take or misses (types are the tool's job)."""
    spec = next(t["function"]["parameters"] for t in TOOL_SPECS if t["function"]["name"] == name)
    extra = set(arguments) - set(spec["properties"])
    missing = set(spec["required"]) - set(arguments)
    if extra or missing:
        return (f"{name} takes {sorted(spec['properties']) or 'no arguments'}"
                + (f"; unexpected {sorted(extra)}" if extra else "")
                + (f"; missing {sorted(missing)}" if missing else ""))  # fmt: skip
    return None


UNAVAILABLE = {"status": "unavailable", "reason": "the code cannot be run here"}


@dataclass
class AuditEnv:
    """``runnable=False`` simulates code that cannot be run here (as most real notebooks):
    the first run is not shown and tools answer ``unavailable``, so the auditor must read."""

    case: T.Case
    max_calls: int = 6
    call_cost: float = 0.05
    runnable: bool = True
    calls: list[dict[str, Any]] = field(default_factory=list)
    answer: dict[str, Any] | None = None
    first_run: dict[str, Any] | None = None

    def reset(self) -> list[dict[str, Any]]:
        self.calls, self.answer = [], None
        self.first_run = T.run_case(self.case) if self.runnable else {
            "status": "unavailable", "error": UNAVAILABLE["reason"], "printed": "",
            "variables": []}  # fmt: skip
        return [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message(self.case, self.first_run)},
        ]

    @property
    def done(self) -> bool:
        return self.answer is not None

    def step(self, name: str, arguments: dict[str, Any] | str | None) -> str:
        """Run one tool call; returns the observation (JSON). ``submit_audit`` ends the
        episode; an invalid answer is returned as errors so the model can fix it."""
        if self.done:
            raise RuntimeError("episode is over")
        if isinstance(arguments, str):
            try:  # raw line breaks inside strings (code in an edit) are accepted
                arguments = json.loads(arguments, strict=False) if arguments.strip() else {}
            except json.JSONDecodeError as e:
                return json.dumps({"error": f"arguments are not JSON: {e}"})
        arguments = arguments or {}
        if not isinstance(arguments, dict):
            return json.dumps({"error": "arguments must be a JSON object"})
        if name == FINAL:
            errors = answer_errors(arguments, self.case.n_lines, len(self.calls))
            if errors:
                return json.dumps({"error": "invalid answer", "problems": errors})
            grade = grade_of(arguments)
            corrected = arguments.get("trust_grade") != grade
            placed, moved = unplaced_lines(arguments, self.case.n_lines)
            self.answer = {**placed, "trust_grade": grade}
            notes = (["trust_grade set from the severities"] if corrected else []) + (
                [f"finding {i}: line outside the code, recorded as no line" for i in moved])
            return json.dumps({"status": "submitted", "trust_grade": grade,
                               **({"note": "; ".join(notes)} if notes else {})})  # fmt: skip
        if name not in TOOL_NAMES:
            return json.dumps({"error": f"unknown tool {name!r}; tools: {list(TOOL_NAMES)}"})
        if len(self.calls) >= self.max_calls:
            return json.dumps({"error": f"tool budget of {self.max_calls} calls used; submit"})
        problem = argument_errors(name, arguments)
        if problem:  # not counted as a call: nothing was run
            return json.dumps({"error": problem})
        if not self.runnable:
            obs = dict(UNAVAILABLE)
        else:
            try:
                obs = T.TOOLS[name](self.case, **arguments)
            except Exception as e:  # noqa: BLE001 - a tool bug must not end the episode
                obs = {"status": "tool_error", "error": f"{type(e).__name__}: {e}"[:300]}
        obs = {"call": len(self.calls) + 1, **obs}
        self.calls.append({"tool": name, "arguments": arguments, "observation": obs})
        return json.dumps(obs, default=str)
