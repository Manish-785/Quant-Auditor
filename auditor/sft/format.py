"""Prompt and target for one auditor SFT example (the design notes sections 6 and 8).

**Prompt** (system + user). The user message holds only what an auditor would see: the code
with line numbers, the result the code reports, and the output of every applicable
diagnostic. Labels and generation details (``injected``, ``variant``, ``knobs``,
``params``, ids, seeds) never enter it. Each diagnostic's own severity guess and rule name
are left out of its details too, so the model learns the thresholds instead of copying them.
All numbers are rounded to 4 significant digits, the same way in the prompt and the target,
so every number in the target appears in the prompt.

**Target**: an auditor output that passes ``schemas/auditor_v3.json`` and
:func:`auditor.contracts.validate_audit_output`. Each finding cites the diagnostic its label
was computed from (for look-ahead, ``truncation_test``, or ``shift_test`` when the
truncation test did not fire), the labelled line, the labelled
severity, and an explanation built from a fixed sentence per flaw type and numbers from the
cited diagnostic (no LLM-written text). ``trust_grade`` follows a fixed rule from the
severities: A clean, B only low findings, C one medium, D two or more medium, F any high.
"""

from __future__ import annotations

import json
import math
from typing import Any

from auditor.contracts import COST_EVIDENCE_KEYS, DIAGNOSTICS, validate_audit_output

PROMPT_VERSION = "1"
DROP_DETAILS = {"severity", "rule", "reason", "test", "report_start", "cuts", "errors"}

SYSTEM_PROMPT = """You audit trading backtests for methodology flaws. You get the code (with \
line numbers), the result it reports, and the output of diagnostics: each diagnostic re-runs \
the code with one detail changed. "before" is the code as written, "after" the changed run, \
both on the reported period; z is the test statistic of the difference.

Flaw types and the diagnostic that exposes each:
- COSTS_MISSING (cost_test): no trading costs charged, or defined but not applied. \
cost_charged_bps is what the code charges; break_even_bps is the cost per side at which the \
strategy stops making money; cost_range_bps is the realistic range.
- SAME_BAR_FILL (fill_lag_test): orders filled at the close of the bar that produced the signal.
- LOOKAHEAD_SHIFT (truncation_test or shift_test): the signal uses data from after the \
decision. truncation_test removes later prices and counts past positions that change.
- FWD_LABEL_OVERLAP (purge_test): forward-looking labels overlap the train/test boundary.
- SHUFFLED_CV (time_split_test): a shuffled train/test split on time series.
- FULL_SAMPLE_FIT (expanding_refit_test): parameters fitted on the full sample.
- HINDSIGHT_UNIVERSE (universe_test): assets chosen with hindsight (today's winners).
- IN_SAMPLE_REPORT (oos_test): parameters chosen on the data the result is reported on; \
expected_inflation is how much choosing the best of the grid adds to the Sharpe by luck alone.

A diagnostic changing the result is evidence only if the code has the flaw; read the code. \
Severity measures how much the flaw overstates the result: high if it changes the \
conclusion, medium if it overstates it materially, low if the effect is small or makes the \
result look worse.

Answer with JSON only: {"verdict": "flawed" | "clean", "findings": [...], "trust_grade": \
"A" | "B" | "C" | "D" | "F"}. Each finding: flaw_type, line (where the flaw takes effect), \
evidence (diagnostic, metric, before, after, cost_model, z if given; for COSTS_MISSING also \
break_even_bps, cost_range_bps, annual_turnover), severity, explanation (one or two plain \
sentences). A clean backtest has no findings. trust_grade: A clean, B only low findings, C one \
medium, D two or more medium, F any high."""


def r4(x: Any) -> Any:
    """Round floats (also inside lists and dicts) to 4 significant digits; values below 1e-9
    in size (floating-point residue such as a charged cost of -2e-13) become 0."""
    if isinstance(x, bool) or x is None or isinstance(x, int | str):
        return x
    if isinstance(x, float):
        if not math.isfinite(x):
            return None
        return 0.0 if abs(x) < 1e-9 else float(f"{x:.4g}")
    if isinstance(x, dict):
        return {k: r4(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [r4(v) for v in x]
    return x


def _diagnostic_for_prompt(d: dict[str, Any]) -> dict[str, Any]:
    out = {k: d[k] for k in ("metric", "before", "after", "cost_model")}
    details = {k: v for k, v in d["details"].items() if k not in DROP_DETAILS}
    return r4({**out, **details})


def numbered(code: str) -> str:
    lines = code.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{i:>{width}}| {ln}" for i, ln in enumerate(lines, 1))


def user_prompt(item: dict[str, Any]) -> str:
    m = item["metrics"]
    reported = f"Sharpe {r4(m['sharpe'])}, total return {r4(m['total_return'])}"
    if "accuracy" in m:
        reported += f", accuracy {r4(m['accuracy'])}"
    reported += f", from {m['report_start']} ({m['n_days']} days, {m['n_trades']} trades)"
    # a fixed order: the generator lists the measuring diagnostic first on flawed items, so
    # the stored order would give the label away
    names = [n for n in DIAGNOSTICS if n in item["diagnostics"]]
    shown = {n: _diagnostic_for_prompt(item["diagnostics"][n]) for n in names}
    diags = "\n".join(f"{n}: {json.dumps(d, separators=(', ', ': '))}" for n, d in shown.items())
    return (
        "Audit this backtest.\n\n"
        f"Code:\n```python\n{numbered(item['code'])}\n```\n\n"
        f"Backtest result on the reported period: {reported}.\n\n"
        f"Diagnostics:\n{diags}"
    )


def _evidence(flaw: str, d: dict[str, Any]) -> dict[str, Any]:
    ev = {k: d[k] for k in ("diagnostic", "metric", "before", "after", "cost_model")}
    if "z" in d["details"]:
        ev["z"] = d["details"]["z"]
    if flaw == "COSTS_MISSING":
        ev.update({k: d["details"][k] for k in COST_EVIDENCE_KEYS})
    return r4(ev)


SEVERITY_SENTENCE = {
    "high": "This changes the conclusion.",
    "medium": "This overstates the result.",
    "low": "The effect on the result is small.",
}


def explanation(flaw: str, d: dict[str, Any], severity: str) -> str:
    """Fixed sentence per flaw type with numbers from the cited diagnostic (rounded as in
    the prompt), plus a sentence for the severity."""
    b, a = r4(d["before"]), r4(d["after"])
    det = r4(d["details"])
    if flaw == "COSTS_MISSING":
        lo, hi = det["cost_range_bps"]
        be = det["break_even_bps"]
        be_text = (
            "it loses money before costs"
            if be is None or be <= 0
            else f"it breaks even at {be} bps per side against realistic costs of {lo} to {hi} bps"
        )
        text = (
            f"The backtest charges no trading costs; {be_text}. "
            f"With realistic costs the Sharpe is {a} instead of {b}."
        )
    elif flaw == "SAME_BAR_FILL":
        text = (
            "Orders are filled at the close of the bar that produced the signal. "
            f"Filling one bar later gives a Sharpe of {a} instead of {b}."
        )
    elif flaw == "LOOKAHEAD_SHIFT":
        if d["diagnostic"] == "truncation_test":
            text = (
                "The signal uses prices from after the decision: removing the prices after "
                "a checked date changes the positions before it (share of checked dates "
                f"affected: {a})."
            )
        else:
            text = f"Delaying the signal by one bar gives a Sharpe of {a} instead of {b}."
    elif flaw == "FWD_LABEL_OVERLAP":
        text = (
            "Forward-looking labels overlap the train/test boundary. "
            f"Purging the boundary gives a Sharpe of {a} instead of {b}."
        )
    elif flaw == "SHUFFLED_CV":
        text = (
            "The train/test split is shuffled, so overlapping labels fall on both sides. "
            f"On the same test days a time-ordered split gives accuracy {a} instead of {b}."
        )
    elif flaw == "FULL_SAMPLE_FIT":
        text = (
            "Parameters are fitted on the full sample, including future data. "
            f"Refitting on past data only gives a Sharpe of {a} instead of {b}."
        )
    elif flaw == "HINDSIGHT_UNIVERSE":
        text = (
            "The assets are a hand-picked list of later winners. "
            f"On a comparable universe chosen without hindsight the Sharpe is {a} instead of {b}."
        )
    elif flaw == "IN_SAMPLE_REPORT":
        n, infl = det["n_trials"], det["expected_inflation"]
        text = (
            "Parameters were chosen on the same data the result is reported on: the best of "
            f"{n} settings; selection alone is expected to add about {infl} to the Sharpe. "
            f"Out of sample the Sharpe is {a} instead of {b}."
        )
    else:
        raise ValueError(f"unknown flaw type {flaw}")
    return f"{text} {SEVERITY_SENTENCE[severity]}"


def cited_diagnostic(item: dict[str, Any], finding: dict[str, Any]) -> str:
    """The diagnostic a finding cites: the one its label was measured with, except for a
    look-ahead the truncation test did not catch (e.g. code that never trades in the
    reported period): then ``shift_test``, so the evidence never reads "no effect" next to a
    claim that future data are used."""
    name = finding["diagnostic"]
    if (
        finding["flaw_type"] == "LOOKAHEAD_SHIFT"
        and name == "truncation_test"
        and not item["diagnostics"][name]["after"]
    ):
        return "shift_test"
    return name


def trust_grade(severities: list[str]) -> str:
    if not severities:
        return "A"
    if "high" in severities:
        return "F"
    n_medium = severities.count("medium")
    return "D" if n_medium >= 2 else "C" if n_medium == 1 else "B"


def target(item: dict[str, Any]) -> dict[str, Any]:
    findings = []
    for f in sorted(item["findings"], key=lambda f: (f["line"], f["flaw_type"])):
        d = item["diagnostics"][cited_diagnostic(item, f)]
        findings.append({
            "flaw_type": f["flaw_type"],
            "line": f["line"],
            "evidence": _evidence(f["flaw_type"], d),
            "severity": f["severity"],
            "explanation": explanation(f["flaw_type"], d, f["severity"]),
        })  # fmt: skip
    out = {
        "verdict": item["verdict"],
        "findings": findings,
        "trust_grade": trust_grade([f["severity"] for f in findings]),
    }
    validate_audit_output(out, item["n_lines"])
    return out


def example(item: dict[str, Any], split: str) -> dict[str, Any]:
    """One training example in the shared format (section 6): ``id, task, prompt, target,
    meta``. ``meta`` carries what scoring needs (line spans) and what the split was built
    from; it must never be shown to the model."""
    return {
        "id": item["id"],
        "task": "audit",
        "prompt": user_prompt(item),
        "target": target(item),
        "meta": {
            "split": split,
            "group": item["template"],
            "family": item["family"],
            "pair_id": item["pair_id"],
            "role": item["role"],
            # the pair's injected flaw(s); "none" on the clean control
            "bug_type": "+".join(item["injected"]) if item["role"] == "flawed" else "none",
            "pair_bug_type": "+".join(item["injected"]),
            "n_lines": item["n_lines"],
            # every line that differs from the clean control for that flaw (all its slots)
            "line_spans": {
                f["flaw_type"]: sorted(f["slot_spans"].values()) for f in item["findings"]
            },
            "prompt_version": PROMPT_VERSION,
        },
    }


def target_text(target_obj: dict[str, Any]) -> str:
    """The assistant message: the target as one line of JSON (what the model is trained to
    write and what constrained decoding produces)."""
    return json.dumps(target_obj, ensure_ascii=False)


def messages(ex: dict[str, Any]) -> list[dict[str, str]]:
    """Chat messages for SFT: system prompt, user prompt, assistant answer."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": ex["prompt"]},
        {"role": "assistant", "content": target_text(ex["target"])},
    ]
