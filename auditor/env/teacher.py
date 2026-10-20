"""Scripted teacher: multi-turn trajectories for supervised training (context.md section 6.5).

The teacher knows the label of a generated item (which flaw, which line, its severity) and
demonstrates a sound investigation with the real tools on the real code. Since v3 (traj-v3)
every decision it takes rests on something the student can see:

1. it states its reading of the code (:func:`auditor.env.reading.reading_notes`: one
   sentence per place the template could hold a flaw, with its line, written alike for
   flawed and clean items), then calls ``truncation_test`` (does anything depend on later
   data?);
2. ``positions_test`` on the strategy's ``weights`` on every item (how much it trades and
   what cost it can bear), saying first what the truncation test showed, including changes
   only at cuts before the reported period (a parameter search, not look-ahead);
3. for each flaw its reading pointed to and the first checks do not already show,
   ``patch_and_run`` with the fix (the clean control's text for the flaw's lines; a same-bar
   fill is delayed one bar), to measure its effect, naming the flaw even when the
   truncation test fired;
4. ``submit_audit`` with the flaw types, lines and severities, each finding citing the call
   that supports it and an explanation built only from what the tools returned.

traj-v2's teacher chose its checks from the label (it patched only flawed items and checked
positions only in cost pairs); the trained model then learned to stop after one test.
Code-only episodes (the code cannot run) state the same reading and answer from it.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from auditor.env.cases import item_case
from auditor.env.env import FINAL, AuditEnv
from auditor.env.reading import reading_notes
from auditor.sft.format import trust_grade

SUSPICION = {
    "COSTS_MISSING": "does not charge trading costs",
    "SAME_BAR_FILL": "fills orders at the close of the bar that produced the signal",
    "LOOKAHEAD_SHIFT": "uses data from after the decision",
    "FWD_LABEL_OVERLAP": "lets forward-looking training labels reach into the test period",
    "SHUFFLED_CV": "splits train and test at random although the data are a time series",
    "FULL_SAMPLE_FIT": "fits its parameters on the full sample",
    "HINDSIGHT_UNIVERSE": "trades a hand-picked list of later winners",
    "IN_SAMPLE_REPORT": "chooses its parameters on the same data it reports",
}
FIX = {
    "COSTS_MISSING": "charge the costs",
    "SAME_BAR_FILL": "fill one bar later",
    "FWD_LABEL_OVERLAP": "purge the labels at the boundary",
    "SHUFFLED_CV": "split by time",
    "FULL_SAMPLE_FIT": "fit on past data only",
    "HINDSIGHT_UNIVERSE": "trade a universe chosen without hindsight",
    "IN_SAMPLE_REPORT": "report only the period after the parameter search",
    "LOOKAHEAD_SHIFT": "use only past data",
}


def fix_edits(flawed: Mapping[str, Any], control: Mapping[str, Any], flaw: str) -> list[dict]:
    """Edits that turn the flawed item's lines for ``flaw`` into the control's. A same-bar
    fill is fixed by filling one bar later (the next close), the change its severity label
    measures (``fill_lag_test``), whatever clean fill the control happens to use."""
    from auditor.templates import TEMPLATES, TemplateInstance

    finding = next(f for f in flawed["findings"] if f["flaw_type"] == flaw)
    t = TEMPLATES[control["template"]]
    knobs = control["knobs"]
    if flaw == "SAME_BAR_FILL":
        knobs = {**flawed["knobs"], "fill": "next_close"}
    clean = TemplateInstance(t, control["params"], knobs).render(**knobs)
    edits = []
    for slot in finding["slots"]:
        lo, hi = finding["slot_spans"][slot]
        edits.append({"line": lo, "new": "\n".join(clean.lines_of(slot))})
        edits += [{"line": n, "new": ""} for n in range(lo + 1, hi + 1)]
    return edits


def _first_change(obs: Mapping[str, Any]) -> tuple[str, str] | None:
    minus = [ln[1:].strip() for ln in obs.get("changed_lines", []) if ln.startswith("-")]
    plus = [ln[1:].strip() for ln in obs.get("changed_lines", []) if ln.startswith("+")]
    if minus and plus:
        return minus[0], plus[0]
    return None


def reported_changes(obs: Mapping[str, Any], report_start: str | None) -> dict[str, str]:
    """Decision series (positions, signals) that the truncation test changed at a cut inside
    the reported period, with that cut. A change at an earlier cut can be a parameter search
    on the data before the reported period, which is not look-ahead in what is reported."""
    out = {}
    for name in obs.get("decision_changed", []):
        cuts = [c for c in obs["changed"][name] if report_start is None or c >= report_start]
        if cuts:
            out[name] = cuts[0]
    return out


def _after_truncation(obs: Mapping[str, Any], report_start: str | None) -> str:
    """What the truncation test showed, said before the next check (empty when it found
    nothing worth a word)."""
    if not obs.get("tested"):
        return "The truncation test could not run this code. "
    found = reported_changes(obs, report_start)
    if found:
        name = sorted(found, key=_priority)[0]
        return (f"Cutting the data at {found[name]} changes {name} on earlier dates, inside the "
                "reported period. ")  # fmt: skip
    if obs.get("decision_changed") and report_start:
        return (f"The positions change only at cuts before the reported period (from "
                f"{report_start}): the parameter search uses that earlier data, which is not "
                "look-ahead in what is reported. ")  # fmt: skip
    return ""


def _explain(flaw: str, call: Mapping[str, Any], report_start: str | None = None) -> str:
    obs = call["observation"]
    if call["tool"] == "truncation_test":
        found = reported_changes(obs, report_start)
        names = sorted(found, key=_priority)[:3]
        if names:
            first = names[0]
            return (f"Cutting the data at {found[first]} changes {', '.join(names)} on earlier "
                    f"dates ({first} from {obs['first_difference'][first]}), so the positions "
                    "use data from after the decision.")  # fmt: skip
        return "The code reads data from after the decision."
    if call["tool"] == "positions_test":
        be, to = obs.get("break_even_bps"), obs.get("annual_turnover")
        cost = obs.get("realistic_cost_bps")
        if be is None:
            return (f"The code charges no trading costs; its positions trade {to} times the "
                    "capital a year and earn nothing before costs to pay for them.")  # fmt: skip
        vs = f" against a realistic {cost[0]} to {cost[1]} bps" if cost else ""
        return (f"The code charges no trading costs; its positions trade {to} times the capital "
                f"a year and break even at {be} bps per side{vs}.")  # fmt: skip
    what = SUSPICION[flaw]
    if obs.get("after", {}).get("status") not in (None, "ok"):
        return f"The code {what}; after the fix the code fails: {obs['after'].get('error')}"[:400]
    sc = obs.get("sharpe_change")
    if flaw == "SHUFFLED_CV":  # measured by accuracy (printed), not by the Sharpe ratio
        sc = None
    if sc and sc.get("difference") is None and sc.get("before") is not None:
        return (
            f"The code {what}; the fix moves the Sharpe ratio of {sc['series']} from "
            f"{sc['before']} over {sc['days_before']} days to {sc['after']} over "
            f"{sc['days_after']} days."
        )[:400]
    if sc and sc.get("difference") is not None:
        z = f", z {sc['z']}" if sc.get("z") is not None else ""
        return (
            f"The code {what}; the fix moves the Sharpe ratio of {sc['series']} from "
            f"{sc['before']} to {sc['after']} (difference {sc['difference']}{z})."
        )[:400]
    change = _first_change(obs)
    if change is None:
        return f"The code {what}; fixing it leaves the printed result unchanged."
    return f"The code {what}; after the fix it prints '{change[1]}' instead of '{change[0]}'."[:400]


def _clean_summary(obs: Mapping[str, Any], report_start: str | None) -> str:
    """What the clean teacher says about the truncation test before submitting: changes at
    cuts before the reported period come from choosing parameters on that data; other
    series that change inside it (no position does) look forward by construction."""
    changed = obs.get("changed") or {}
    if not obs.get("tested"):
        return "The truncation test could not check this code; reading it shows none of the flaws."
    if not changed:
        return "Nothing depends on later data and the code shows none of the flaws."
    if reported_changes(obs, report_start):
        raise ValueError(f"clean item, but positions change at a reported cut: {changed}")
    late = {n for n, cuts in changed.items()
            if report_start is None or any(c >= report_start for c in cuts)}  # fmt: skip
    early = sorted(set(changed) - late, key=_priority)[:3]
    other = sorted(late - set(obs.get("decision_changed", [])), key=_priority)[:3]
    parts = []
    if early:
        parts.append(f"{', '.join(early)} change only at cuts before the reported period, "
                     "where the parameters are chosen")  # fmt: skip
    if other:
        parts.append(
            f"{', '.join(other)} change but no position does: they look forward by "
            "construction (labels) and are used only where that future is past"
        )
    return "; ".join(parts) + (". The reported positions use only past data and the code "
                               "shows none of the flaws.")  # fmt: skip


def _priority(name: str) -> tuple[int, str]:
    """Decision series first (they show where the look-ahead enters), then the rest."""
    for rank, key in enumerate(("weight", "position", "signal", "pred", "score")):
        if key in name.lower():
            return rank, name
    return 9, name


def _say(text: str, name: str, arguments: dict[str, Any], k: int) -> dict[str, Any]:
    return {"role": "assistant", "content": text, "tool_calls": [{
        "id": f"call_{k}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)}}]}  # fmt: skip


def trajectory(
    item: Mapping[str, Any], partner: Mapping[str, Any], runnable: bool = True, **case_kw: Any
) -> dict:
    """The teacher's episode for ``item`` (``partner`` is the other item of its pair).
    ``runnable=False``: the code cannot be run, so the teacher answers from the code alone
    (evidence 0, severity "unknown"). Returns ``{"messages", "answer", "calls"}``."""
    env = AuditEnv(item_case(item, **case_kw), max_calls=8, runnable=runnable)
    messages = env.reset()
    if not runnable:
        return _code_only(item, env, messages)
    k = 0

    def call(text: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        nonlocal k
        k += 1
        messages.append(_say(text, name, arguments, k))
        obs = env.step(name, arguments)
        messages.append({"role": "tool", "tool_call_id": f"call_{k}", "name": name,
                         "content": obs})  # fmt: skip
        return env.calls[-1]

    flawed_item = item if item["role"] == "flawed" else partner
    control = partner if item["role"] == "flawed" else item
    support: dict[str, int] = {}

    report_start = item["metrics"].get("report_start")
    # the same reading and the same first checks on every item (v3): what the teacher does
    # next follows from what it read, which the student sees too, never from the label
    reading = " ".join(reading_notes(item))
    trunc = call(f"Reading the code: {reading} First check whether any series the code "
                 "computes depends on later data.", "truncation_test", {})  # fmt: skip
    shows_lookahead = bool(reported_changes(trunc["observation"], report_start))
    pos = call(_after_truncation(trunc["observation"], report_start) + "Check the positions on "
               "their own: how much they trade and what cost per side they can bear.",
               "positions_test", _weights_args(item))  # fmt: skip
    if pos["observation"].get("status") == "ok":
        support["COSTS_MISSING"] = k
    for f in item["findings"] if item["role"] == "flawed" else []:
        flaw = f["flaw_type"]
        if flaw == "LOOKAHEAD_SHIFT" and shows_lookahead:
            support[flaw] = 1
            continue
        if flaw == "COSTS_MISSING" and support.get(flaw):
            continue
        why = (" That is what the truncation test picked up, not a shifted signal."
               if shows_lookahead and flaw != "LOOKAHEAD_SHIFT" else "")  # fmt: skip
        call(f"Line {f['line']} {SUSPICION[flaw]}.{why} {FIX[flaw].capitalize()} and compare.",
             "patch_and_run", {"edits": fix_edits(flawed_item, control, flaw)})  # fmt: skip
        support[flaw] = k

    if item["role"] == "flawed":
        findings = []
        for f in sorted(item["findings"], key=lambda f: f["line"]):
            n = support.get(f["flaw_type"]) or 1
            findings.append(
                {
                    "flaw_type": f["flaw_type"],
                    "line": f["line"],
                    "severity": f["severity"],
                    "evidence_call": n,
                    "explanation": _explain(f["flaw_type"], env.calls[n - 1], report_start),
                }
            )
        answer = {"verdict": "flawed", "findings": findings,
                  "trust_grade": trust_grade([f["severity"] for f in findings])}  # fmt: skip
        text = "The evidence is in; submitting."
    else:
        answer = {"verdict": "clean", "findings": [], "trust_grade": "A"}
        text = _clean_summary(trunc["observation"], report_start)
    k += 1
    messages.append(_say(text, FINAL, answer, k))
    result = env.step(FINAL, answer)
    if not env.done:
        raise ValueError(f"{item['id']}: teacher answer rejected: {result}")
    return {"messages": messages, "answer": answer, "calls": env.calls,
            "printed": env.first_run.get("printed", "")}  # fmt: skip


def _code_only(item: Mapping[str, Any], env: AuditEnv, messages: list) -> dict:
    notes = " ".join(reading_notes(item))
    if item["role"] == "flawed":
        findings = [
            {
                "flaw_type": f["flaw_type"],
                "line": f["line"],
                "severity": "unknown",
                "evidence_call": 0,
                "explanation": f"The code {SUSPICION[f['flaw_type']]} (line {f['line']}); "
                "it could not be run here, so the effect is not measured.",
            }
            for f in sorted(item["findings"], key=lambda f: f["line"])
        ]
        grade = trust_grade(["medium"] * len(findings))  # unmeasured counts as medium
        answer = {"verdict": "flawed", "findings": findings, "trust_grade": grade}
        text = f"The code cannot be run here, so I audit it by reading. {notes}"
    else:
        answer = {"verdict": "clean", "findings": [], "trust_grade": "A"}
        text = (
            f"The code cannot be run here, so I audit it by reading. {notes} None of these "
            "is a flaw."
        )
    messages.append(_say(text, FINAL, answer, 1))
    result = env.step(FINAL, answer)
    if not env.done:
        raise ValueError(f"{item['id']}: teacher answer rejected: {result}")
    return {"messages": messages, "answer": answer, "calls": env.calls,
            "printed": env.first_run.get("printed", "")}  # fmt: skip


def _weights_args(item: Mapping[str, Any]) -> dict[str, Any]:
    ticker = item["params"].get("TICKER")
    start = item["metrics"].get("report_start")
    return {"variable": "weights", **({"symbol": ticker} if ticker else {}),
            **({"start": start} if start else {})}  # fmt: skip
