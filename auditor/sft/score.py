"""Scoring auditor outputs against SFT targets (the design notes section 9): the metrics the
evaluation reports and the pieces GRPO rewards are built from.

Per example (:func:`score`):

* ``valid``: parses as JSON and passes the schema and the contract checks;
* ``verdict_correct``; ``false_alarm`` (a clean control called flawed, or given findings);
* per flaw type: found (true positive), missed, or claimed but absent (false positive);
* ``line_correct``: for each flaw found, the cited line lies inside one of the flaw's slot
  spans (the lines that differ from the clean control);
* ``severity_correct`` for each flaw found (only the first finding of each type counts);
* ``grounded``: every finding's evidence copies its diagnostic's ``before``/``after`` from
  the prompt (no invented numbers).

An output that does not parse counts as wrong on everything (verdict included).
:func:`aggregate` turns per-example scores into the headline metrics.
"""

from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any

from auditor.contracts import FLAW_TYPES, audit_output_errors

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$")


def parse_output(text: str) -> dict[str, Any] | None:
    """The JSON object in a model's answer (code fences allowed), or None."""
    try:
        obj = json.loads(_FENCE.sub("", text.strip()))
    except (json.JSONDecodeError, TypeError):
        return None
    return obj if isinstance(obj, dict) else None


def prompt_diagnostics(prompt: str) -> dict[str, dict[str, Any]]:
    """The diagnostics block of a prompt built by :func:`auditor.sft.format.user_prompt`."""
    block = prompt.split("\nDiagnostics:\n", 1)[1]
    out = {}
    for line in block.splitlines():
        name, _, payload = line.partition(": ")
        out[name] = json.loads(payload)
    return out


def _findings(pred: dict[str, Any] | None) -> list[dict[str, Any]]:
    fs = pred.get("findings") if isinstance(pred, dict) else None
    return [f for f in fs if isinstance(f, dict)] if isinstance(fs, list) else []


def _str(x: Any) -> str | None:
    return x if isinstance(x, str) else None


def score(pred: dict[str, Any] | None, example: dict[str, Any]) -> dict[str, Any]:
    target, meta = example["target"], example["meta"]
    valid = pred is not None and not audit_output_errors(pred, meta["n_lines"])
    verdict = pred.get("verdict") if isinstance(pred, dict) else None
    true_types = {f["flaw_type"] for f in target["findings"]}
    preds = _findings(pred)
    pred_types = {_str(f.get("flaw_type")) for f in preds} & set(FLAW_TYPES)
    diags = prompt_diagnostics(example["prompt"])
    lines, severities = {}, {}
    for flaw in true_types & pred_types:
        # only the first finding of a type counts: listing the same flaw at several lines or
        # severities must not earn credit for any of them
        first = next(f for f in preds if f.get("flaw_type") == flaw)
        line = first.get("line")
        spans = meta["line_spans"][flaw]
        lines[flaw] = isinstance(line, int) and any(lo <= line <= hi for lo, hi in spans)
        want = next(f["severity"] for f in target["findings"] if f["flaw_type"] == flaw)
        severities[flaw] = first.get("severity") == want
    grounded = pred is not None
    for f in preds:
        ev = f.get("evidence") if isinstance(f.get("evidence"), dict) else {}
        d = diags.get(_str(ev.get("diagnostic")))
        if d is None or ev.get("before") != d["before"] or ev.get("after") != d["after"]:
            grounded = False
    says_flawed = verdict == "flawed" or bool(preds)
    return {
        "valid": valid,
        "verdict_correct": verdict == target["verdict"],
        "target_verdict": target["verdict"],
        # a clean backtest called flawed, or given findings under a "clean" verdict
        "false_alarm": target["verdict"] == "clean" and says_flawed,
        "true_types": sorted(true_types),
        "pred_types": sorted(pred_types),
        "line_correct": lines,
        "severity_correct": severities,
        "grounded": grounded and bool(preds) if verdict == "flawed" else grounded,
    }


def _f1(tp: int, fp: int, fn: int) -> dict[str, float]:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "support": tp + fn}  # fmt: skip


def aggregate(scores: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(scores)
    clean = [s for s in scores if s["target_verdict"] == "clean"]
    flawed = [s for s in scores if s["target_verdict"] == "flawed"]
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0])
    for s in scores:
        t, p = set(s["true_types"]), set(s["pred_types"])
        for flaw in t | p:
            counts[flaw][0] += flaw in t and flaw in p
            counts[flaw][1] += flaw in p and flaw not in t
            counts[flaw][2] += flaw in t and flaw not in p
    per_type = {f: _f1(*counts[f]) for f in FLAW_TYPES if f in counts}
    found_lines = [ok for s in scores for ok in s["line_correct"].values()]
    found_sev = [ok for s in scores for ok in s["severity_correct"].values()]

    def mean(xs):
        return sum(xs) / len(xs) if xs else float("nan")

    return {
        "n": n,
        "valid_rate": mean([s["valid"] for s in scores]),
        "verdict_accuracy": mean([s["verdict_correct"] for s in scores]),
        "verdict_accuracy_valid_only": mean([s["verdict_correct"] and s["valid"] for s in scores]),
        "false_alarm_rate": mean([s["false_alarm"] for s in clean]),
        "detection_rate": mean([s["verdict_correct"] for s in flawed]),
        "per_type": per_type,
        "macro_f1": mean([v["f1"] for v in per_type.values() if v["support"]]),
        "localization_accuracy": mean(found_lines),
        "severity_accuracy": mean(found_sev),
        "grounded_rate": mean([s["grounded"] for s in scores]),
    }
