"""Scoring multi-turn audits against item labels, and the GRPO reward (the design notes 6.5, 8).

:func:`score_episode` returns the same per-episode fields as :func:`auditor.sft.score.score`
(so :func:`auditor.sft.score.aggregate` gives the headline metrics) plus the number of tool
calls. ``grounded``: every number in the findings' explanations (with its sign) appears in
the printed output, a tool result of the episode or the code, or is a cited line number (no
invented numbers). In an episode where the code could be run (``runnable``), a severity
"unknown" counts as a wrong severity: the tools were there to measure it.

:func:`reward`: +1 correct verdict; -2 more for calling a clean backtest flawed (calibration
is the headline metric); +0.5 per correctly named flaw type, -0.5 per type claimed but absent;
+0.25 per correct line and per correct severity; -0.5 if a finding states a number that
appears nowhere in what the episode showed; -``call_cost`` per tool call; -1 for an invalid
or missing answer.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from auditor.contracts import FLAW_TYPES

# a minus is a sign only at the start of a token ("2014-01-01" gives 2014, 01, 01)
_NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?|\d+(?:\.\d+)?")


def labels(item: Mapping[str, Any]) -> dict[str, Any]:
    """What scoring needs from a generated item."""
    return {
        "verdict": item["verdict"],
        "findings": {
            f["flaw_type"]: {"spans": sorted(f["slot_spans"].values()), "severity": f["severity"]}
            for f in item["findings"]
        },
    }


def _numbers(text: str) -> set[str]:
    return set(_NUM.findall(text))


def score_episode(
    answer: Mapping[str, Any] | None,
    label: Mapping[str, Any],
    calls: Sequence[Mapping[str, Any]],
    printed: str = "",
    code: str = "",
    runnable: bool = True,
) -> dict[str, Any]:
    findings = [f for f in (answer or {}).get("findings", []) if isinstance(f, dict)]
    verdict = (answer or {}).get("verdict")
    true_types = set(label["findings"])
    pred_types = {f.get("flaw_type") for f in findings if isinstance(f.get("flaw_type"), str)}
    pred_types &= set(FLAW_TYPES)
    lines, severities = {}, {}
    for flaw in true_types & pred_types:
        first = next(f for f in findings if f.get("flaw_type") == flaw)
        line, want = first.get("line"), label["findings"][flaw]
        lines[flaw] = isinstance(line, int) and any(lo <= line <= hi for lo, hi in want["spans"])
        if first.get("severity") != "unknown":
            severities[flaw] = first.get("severity") == want["severity"]
        elif runnable:  # could have measured it
            severities[flaw] = False
        # code-only episodes: nothing could be measured, severity not scored
    seen = _numbers(printed) | _numbers(json.dumps([c["observation"] for c in calls]))
    seen |= _numbers(code) | {str(f.get("line")) for f in findings}  # constants, line numbers
    explained = " ".join(str(f.get("explanation", "")) for f in findings)
    grounded = answer is not None and _numbers(explained) <= seen
    return {
        "valid": answer is not None,
        "verdict_correct": verdict == label["verdict"],
        "target_verdict": label["verdict"],
        "false_alarm": label["verdict"] == "clean" and (verdict == "flawed" or bool(findings)),
        "true_types": sorted(true_types),
        "pred_types": sorted(pred_types),
        "line_correct": lines,
        "severity_correct": severities,
        "grounded": grounded,
        "n_calls": len(calls),
    }


def reward(s: Mapping[str, Any], call_cost: float = 0.05) -> float:
    """GRPO reward from a :func:`score_episode` result."""
    if not s["valid"]:
        return -1.0 - call_cost * s["n_calls"]
    r = 1.0 if s["verdict_correct"] else 0.0
    r -= 2.0 if s["false_alarm"] else 0.0
    t, p = set(s["true_types"]), set(s["pred_types"])
    r += 0.5 * len(t & p) - 0.5 * len(p - t)
    r += 0.25 * sum(s["line_correct"].values()) + 0.25 * sum(s["severity_correct"].values())
    r -= 0.0 if s["grounded"] else 0.5
    return r - call_cost * s["n_calls"]
