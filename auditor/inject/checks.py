"""Dataset-level checks on generated items (context.md section 5.1).

Pairs are checked one at a time when they are built (:func:`auditor.inject.make_pair`: the
two texts differ only inside the flaw's slots). These checks look across the whole dataset:

* ids are unique and every item has the fields training needs;
* the same code never appears with two different labels (a contradiction), and repeated
  code is counted;
* every finding's line lies inside the code and inside its slot span;
* the label is balanced: each flaw type has as many clean controls as flawed items;
* :func:`signatures` lists, per flaw type, how the flawed slot text differs from the clean
  one (numbers normalised), so a person can confirm each form is the flaw and nothing else.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable
from typing import Any

from auditor.contracts import FLAW_TYPES, SEVERITIES

REQUIRED = ("id", "pair_id", "template", "family", "role", "verdict", "code", "n_lines",
            "findings", "knobs", "params", "metrics")  # fmt: skip


def check_items(items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Return a report; ``report["errors"]`` lists every problem (empty = all checks pass)."""
    items = list(items)
    errors: list[str] = []
    ids = Counter(it["id"] for it in items)
    errors += [f"duplicate id {i}" for i, n in ids.items() if n > 1]

    by_code: dict[str, set] = defaultdict(set)
    balance: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        missing = [k for k in REQUIRED if k not in it]
        if missing:
            errors.append(f"{it.get('id')}: missing {missing}")
            continue
        types = tuple(sorted(f["flaw_type"] for f in it["findings"]))
        by_code[it["code"]].add((it["verdict"], types))
        if (it["verdict"] == "clean") != (not it["findings"]):
            errors.append(f"{it['id']}: verdict {it['verdict']} with {len(types)} findings")
        if len(it["code"].splitlines()) != it["n_lines"]:
            errors.append(f"{it['id']}: n_lines does not match the code")
        for f in it["findings"]:
            if f["flaw_type"] not in FLAW_TYPES:
                errors.append(f"{it['id']}: unknown flaw type {f['flaw_type']}")
            if f["severity"] not in SEVERITIES:
                errors.append(f"{it['id']}: bad severity {f['severity']}")
            first, last = f["line_span"]
            if not 1 <= first <= f["line"] <= last <= it["n_lines"]:
                errors.append(f"{it['id']}: line {f['line']} outside {f['line_span']}")
        for name in it["injected"]:
            balance[name][it["role"]] += 1

    contradictions = {c: v for c, v in by_code.items() if len(v) > 1}
    errors += [f"same code with labels {sorted(v)}" for v in contradictions.values()]
    for name, c in balance.items():
        if c["flawed"] != c["control"]:
            errors.append(f"{name}: {c['flawed']} flawed vs {c['control']} controls")
    code_counts = Counter(it["code"] for it in items)
    repeats = sum(n - 1 for n in code_counts.values() if n > 1)
    return {
        "n_items": len(items),
        "n_unique_code": len(code_counts),
        "repeated_code_items": repeats,
        "contradictions": len(contradictions),
        "balance": {k: dict(v) for k, v in sorted(balance.items())},
        "errors": errors,
    }


# numbers of two or more digits and decimals; single digits (shift(1) vs shift(2), a zero
# cost) stay visible because they are often the flaw
_NUM = re.compile(r"(?<![\w.])-?(\d{2,}(\.\d+)?|\d\.\d+)(?![\w])")
_STR = re.compile(r'"[^"]*"|\'[^\']*\'')


def _normalise(lines: list[str]) -> str:
    return " | ".join(_NUM.sub("N", _STR.sub("S", ln.strip())) for ln in lines)


def signatures(items: Iterable[dict[str, Any]]) -> dict[str, Counter]:
    """Per flaw type: ``"slot: clean text  ->  flawed text"`` (numbers and strings normalised)
    with counts, re-rendered from each flawed item's parameters and knobs."""
    from auditor.templates import TEMPLATES, TemplateInstance

    items = list(items)
    controls = {it["pair_id"]: it for it in items if it["role"] == "control"}
    out: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        if it["role"] != "flawed":
            continue
        ctrl_knobs = controls[it["pair_id"]]["knobs"]
        inst = TemplateInstance(TEMPLATES[it["template"]], it["params"], ctrl_knobs)
        flawed, clean = inst.render(**it["knobs"]), inst.render(**ctrl_knobs)
        for f in it["findings"]:
            for slot in f["slots"]:
                a, b = _normalise(clean.lines_of(slot)), _normalise(flawed.lines_of(slot))
                out[f["flaw_type"]][f"{slot}: {a}  ->  {b}"] += 1
    return out
