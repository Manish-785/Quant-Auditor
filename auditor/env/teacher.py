"""Scripted teacher: multi-turn trajectories for supervised training (the design notes section 6.5).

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

Since v6 (traj-v6) a PUBLICATION_LAG finding found by the truncation test names its cause,
the fundamentals dating line, instead of the look-ahead wording ("uses data from after the
decision"): the v5 model read the pipeline flaw's tool evidence as LOOKAHEAD_SHIFT or ignored
it. traj-v6 also has more pipeline pairs (fund-v2, four ways of writing the lag).

Since v5 (traj-v5) the truncation test is asked for the reported period only (``start``):
the GRPO model of 2026-10-26 raised most of its false alarms by reading a change at a cut
before the reported period (its parameter search) as look-ahead, without comparing the
dates. PUBLICATION_LAG (fundamental templates) is in the contract from v5.

Since v4 (traj-v4) the verdict is written out before any answer, alike on flawed and clean
items: after the first checks the teacher goes through each place it read (one line each:
what the code does there, "ok" or the flaw type, with the tool numbers that bear on it) and
ends with "Flaws: ..." or "No flaw." (:func:`checklist`); patches and the answer follow.
traj-v3 decided in the last message only, by its first words ("The evidence is in" always
preceded a flawed answer, a summary a clean one): the trained model read clean code
correctly on its own (5.6% false alarms code-only) but, after the tools, flagged 80% of
clean items, nearly all of which it had read as clean.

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
    "PUBLICATION_LAG": "uses fundamentals before they were filed",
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
    "PUBLICATION_LAG": "date each fact by when it was filed",
}


def fix_edits(flawed: Mapping[str, Any], control: Mapping[str, Any], flaw: str) -> list[dict]:
    """Edits that turn the flawed item's lines for ``flaw`` into the control's. A same-bar
    fill is fixed by filling one bar later (the next close), the change its severity label
    measures (``fill_lag_test``), whatever clean fill the control happens to use."""
    from auditor.templates import ALL_TEMPLATES, TemplateInstance

    finding = next(f for f in flawed["findings"] if f["flaw_type"] == flaw)
    t = ALL_TEMPLATES[control["template"]]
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


def _explain(flaw: str, call: Mapping[str, Any], report_start: str | None = None,
             line: int | None = None) -> str:  # fmt: skip
    obs = call["observation"]
    if call["tool"] == "truncation_test":
        found = reported_changes(obs, report_start)
        names = sorted(found, key=_priority)[:3]
        # v6: the pipeline flaw names its cause, so it is not read as a shifted signal
        cause = ("so the positions use data from after the decision." if flaw != "PUBLICATION_LAG"
                 else f"which comes from the fundamentals dating (line {line}): each fact is "
                 "dated by the end of the period it describes, so it enters the strategy "
                 "before it was filed.")  # fmt: skip
        if names:
            first = names[0]
            return (f"Cutting the data at {found[first]} changes {', '.join(names)} on earlier "
                    f"dates ({first} from {obs['first_difference'][first]}), {cause}")  # fmt: skip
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


PLACE = {"universe": "Universe", "pit_date": "Fundamentals dating", "lookahead": "Signal", "hedge_ratio": "Fit", "regime": "Fit",
         "scale": "Fit", "trend": "Fit", "search": "Parameter search",
         "split": "Train/test split", "fill": "Fill", "costs": "Costs"}  # fmt: skip
OK = {"universe": "not chosen on later returns", "pit_date": "facts used once they were public",
      "lookahead": "uses data up to each date only",
      "hedge_ratio": "estimated on past data only", "regime": "estimated on past data only",
      "scale": "estimated on past data only", "trend": "estimated on past data only",
      "search": "scored only before the reported period",
      "split": "training labels end before the test period",
      "fill": "orders fill after the close the signal was computed from",
      "costs": "trading costs are charged"}  # fmt: skip
# places where a flaw makes the truncation test change positions inside the reported period
TRUNCATION_SLOTS = ("pit_date", "lookahead", "hedge_ratio", "regime", "scale", "trend", "split",
                    "search")  # fmt: skip


def _span(span: tuple[int, int]) -> str:
    lo, hi = span
    return f"line {lo}" if lo == hi else f"lines {lo}-{hi}"


def _truncation_line(obs: Mapping[str, Any], report_start: str | None) -> str:
    """The truncation test in one line, with the cuts next to the report start."""
    if not obs.get("tested"):
        return "Truncation test: it could not run this code."
    found = reported_changes(obs, report_start)
    if found:
        name = sorted(found, key=_priority)[0]
        where = (f", inside the reported period (from {report_start})" if report_start else "")
        return (f"Truncation test: {name} changes at the cut {found[name]}{where}: later data "
                "reach the positions.")  # fmt: skip
    changed = obs.get("changed") or {}
    if not changed:
        return "Truncation test: nothing depends on later data."
    parts = []
    decision = [n for n in obs.get("decision_changed", []) if n in changed]
    if decision:
        cuts = sorted({c for n in decision for c in changed[n]})
        parts.append(f"positions change only at cuts {', '.join(cuts)}, before the report starts "
                     f"({report_start}): that is the parameter search, not look-ahead")  # fmt: skip
    other = sorted(set(changed) - set(obs.get("decision_changed", [])), key=_priority)[:3]
    if other:
        parts.append(f"{', '.join(other)} change but no position does: they look forward by "
                     "construction (labels) and are used only where that future is past")  # fmt: skip
    return "Truncation test: " + "; ".join(parts) + "."


def checklist(item: Mapping[str, Any], trunc: Mapping[str, Any] | None = None,
              pos: Mapping[str, Any] | None = None) -> str:  # fmt: skip
    """The teacher's verdict, place by place, before it answers (v4): one line per place the
    reading covered ("ok" or the flaw type, with what the tools measured there), then
    "Flaws: TYPE (line n), ..." or "No flaw.". ``trunc``/``pos``: the observations of
    ``truncation_test`` and ``positions_test`` (None in code-only episodes)."""
    from auditor.env.reading import ORDER
    from auditor.templates import ALL_TEMPLATES, TemplateInstance

    knobs = item["knobs"]
    spans = TemplateInstance(ALL_TEMPLATES[item["template"]], item["params"], knobs).render(
        **knobs).slot_lines  # fmt: skip
    flaw_at = {}
    for f in item["findings"] if item["role"] == "flawed" else []:
        for slot in f["slots"]:
            if slot in PLACE:
                flaw_at[slot] = f["flaw_type"]
    report_start = item["metrics"].get("report_start")
    lines = []
    if trunc is not None:
        lines.append("- " + _truncation_line(trunc, report_start))
    fired = trunc is not None and bool(reported_changes(trunc, report_start))
    ok_pos = pos is not None and pos.get("status") == "ok"
    for slot in ORDER:
        if slot not in spans or slot not in PLACE:
            continue
        head = f"{PLACE[slot]} ({_span(spans[slot])}): "
        flaw = flaw_at.get(slot)
        text = f"{SUSPICION[flaw]}: {flaw}" if flaw else f"{OK[slot]}: ok"
        if flaw and fired and slot in TRUNCATION_SLOTS:
            text += ", which is what the truncation test picked up"
        if slot == "costs" and ok_pos:
            be, cost = pos.get("break_even_bps"), pos.get("realistic_cost_bps")
            vs = f", realistic {cost[0]}-{cost[1]}" if cost else ""
            text += (f" (the positions break even at {be} bps per side{vs})" if be is not None
                     else " (the positions earn nothing before costs)")  # fmt: skip
        if slot == "fill" and ok_pos and pos.get("sharpe_same_bar_fill") is not None:
            text += (f" (Sharpe {pos['sharpe_same_bar_fill']} filled at the signal's close, "
                     f"{pos.get('sharpe_next_close_fill')} a bar later)")  # fmt: skip
        lines.append(f"- {head}{text}")
    if trunc is not None and fired and not any(s in TRUNCATION_SLOTS for s in flaw_at):
        raise ValueError(f"{item['id']}: the truncation test fired but no place explains it")
    found = sorted(((f["line"], f["flaw_type"]) for f in item["findings"]) if flaw_at else [])
    end = ("Flaws: " + ", ".join(f"{t} (line {n})" for n, t in found) + "." if found
           else "No flaw.")  # fmt: skip
    return "Going through each place:\n" + "\n".join(lines) + "\n" + end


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
    # v5: the truncation test covers the reported period only (from its first day, read in
    # the code), so a parameter search scored on earlier data is not mistaken for look-ahead
    if report_start:
        trunc = call(f"Reading the code: {reading} First check whether anything the code "
                     f"computes in the reported period (from {report_start}) depends on later "
                     "data.", "truncation_test", {"start": report_start})  # fmt: skip
    else:
        trunc = call(f"Reading the code: {reading} First check whether any series the code "
                     "computes depends on later data.", "truncation_test", {})  # fmt: skip
    shows_lookahead = bool(reported_changes(trunc["observation"], report_start))
    pos = call(_after_truncation(trunc["observation"], report_start) + "Check the positions on "
               "their own: how much they trade and what cost per side they can bear.",
               "positions_test", _weights_args(item))  # fmt: skip
    if pos["observation"].get("status") == "ok":
        support["COSTS_MISSING"] = k
    # v4: the verdict, place by place, before any patch or answer (alike on both items)
    verdict = checklist(item, trunc["observation"], pos["observation"])
    for f in item["findings"] if item["role"] == "flawed" else []:
        flaw = f["flaw_type"]
        if flaw in ("LOOKAHEAD_SHIFT", "PUBLICATION_LAG") and shows_lookahead:
            support[flaw] = 1
            continue
        if flaw == "COSTS_MISSING" and support.get(flaw):
            continue
        lead = f"{verdict}\n" if verdict else ""
        call(f"{lead}Line {f['line']} {SUSPICION[flaw]}. {FIX[flaw].capitalize()} and compare.",
             "patch_and_run", {"edits": fix_edits(flawed_item, control, flaw)})  # fmt: skip
        verdict = ""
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
                    "explanation": _explain(f["flaw_type"], env.calls[n - 1], report_start,
                                            f["line"]),
                }
            )
        answer = {"verdict": "flawed", "findings": findings,
                  "trust_grade": trust_grade([f["severity"] for f in findings])}  # fmt: skip
    else:
        answer = {"verdict": "clean", "findings": [], "trust_grade": "A"}
    text = f"{verdict}\nSubmitting." if verdict else "Measured; submitting."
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
    else:
        answer = {"verdict": "clean", "findings": [], "trust_grade": "A"}
    text = f"The code cannot be run here, so I audit it by reading. {notes}\n{checklist(item)}"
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
