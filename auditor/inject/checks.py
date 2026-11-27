"""Dataset-level checks on generated items (the design notes section 5.1).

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

from auditor.contracts import GENERATED_FLAW_TYPES, SEVERITIES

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
            if f["flaw_type"] not in GENERATED_FLAW_TYPES:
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
    from auditor.templates import ALL_TEMPLATES, TemplateInstance

    items = list(items)
    controls = {it["pair_id"]: it for it in items if it["role"] == "control"}
    out: dict[str, Counter] = defaultdict(Counter)
    for it in items:
        if it["role"] != "flawed":
            continue
        ctrl_knobs = controls[it["pair_id"]]["knobs"]
        inst = TemplateInstance(ALL_TEMPLATES[it["template"]], it["params"], ctrl_knobs)
        flawed, clean = inst.render(**it["knobs"]), inst.render(**ctrl_knobs)
        for f in it["findings"]:
            for slot in f["slots"]:
                a, b = _normalise(clean.lines_of(slot)), _normalise(flawed.lines_of(slot))
                out[f["flaw_type"]][f"{slot}: {a}  ->  {b}"] += 1
    return out


SHARPE_DIAGNOSTICS = ("fill_lag_test", "expanding_refit_test", "purge_test", "universe_test")


def _close(a, b, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)))


def check_evidence(items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Labels vs diagnostics (the design notes 5.4/6.1): for every finding, the cited diagnostic on
    the flawed item reproduces the label's severity, and (single-flaw pairs) its before/after
    are exactly the flawed and control items' reported numbers; clean controls never fail the
    truncation test; both items of a pair carry the same diagnostics. Returns a report with
    ``errors`` and the truncation test's look-ahead detection rate."""
    from auditor import diagnostics as dg

    items = list(items)
    by_pair: dict[str, dict] = defaultdict(dict)
    for it in items:
        by_pair[it["pair_id"]][it["role"]] = it
    errors: list[str] = []
    detected: dict[str, list[bool]] = defaultdict(list)
    for pid, pair in by_pair.items():
        fl, ct = pair["flawed"], pair["control"]
        if set(fl.get("diagnostics", {})) != set(ct.get("diagnostics", {})):
            errors.append(f"{pid}: flawed and control carry different diagnostics")
        for role, it in (("flawed", fl), ("control", ct)):
            cost = it.get("diagnostics", {}).get("cost_test")
            if (
                cost is not None
                and cost["after"] is None
                and cost["details"].get("annual_turnover")
            ):
                # a null shown only for some items would itself tell the label apart
                errors.append(f"{pid}: realistic cost run failed on the {role} item")
        trunc = ct.get("diagnostics", {}).get("truncation_test")
        if trunc is not None and trunc["after"] != 0:
            errors.append(f"{pid}: clean control fails the truncation test")
        single = len(fl["findings"]) == 1
        for f in fl["findings"]:
            ev = fl["diagnostics"].get(f["diagnostic"])
            if ev is None:
                errors.append(f"{pid}: {f['flaw_type']} cites missing {f['diagnostic']}")
                continue
            if f["flaw_type"] in ("LOOKAHEAD_SHIFT", "PUBLICATION_LAG"):  # measured vs true fix
                key = it_key(fl) + ("" if f["flaw_type"] == "LOOKAHEAD_SHIFT" else ":PUBLICATION_LAG")
                detected[key].append(ev["after"] > 0)
                continue
            if dg.severity(ev) != f["severity"]:
                errors.append(
                    f"{pid}: {f['diagnostic']} gives {dg.severity(ev)}, label {f['severity']}"
                )
            if not single:
                continue
            fm, cm, d = fl["metrics"], ct["metrics"], ev["details"]
            name = ev["diagnostic"]
            if name in SHARPE_DIAGNOSTICS:
                pairs_ = [(d["sharpe_before"], fm["sharpe"]), (d["sharpe_after"], cm["sharpe"])]
                if name == "fill_lag_test" and ct["knobs"]["fill"] != "next_close":
                    pairs_ = pairs_[:1]  # the control fills at the next open, not one bar later
            elif name == "oos_test":
                pairs_ = [(ev["before"], fm["sharpe"]), (ev["after"], cm["sharpe"])]
            elif name == "cost_test":
                pairs_ = [(ev["before"], fm["sharpe"])]
            elif name == "time_split_test":
                pairs_ = [(d["reported_accuracy_before"], fm["accuracy"]),
                          (d["reported_accuracy_after"], cm["accuracy"])]  # fmt: skip
            else:
                pairs_ = []
            for got, want in pairs_:
                if not _close(got, want):
                    errors.append(f"{pid}: {name} reports {got}, item metric is {want}")
    return {
        "n_pairs": len(by_pair),
        "lookahead_detected_by_truncation": {
            k: f"{sum(v)}/{len(v)}" for k, v in sorted(detected.items())
        },
        "errors": errors,
    }


def it_key(item: dict[str, Any]) -> str:
    return item["template"]


def _baseline_says_flawed(item: dict[str, Any]) -> bool:
    d = item.get("diagnostics", {})
    if d.get("truncation_test", {}).get("after", 0):
        return True
    charged = d.get("cost_test", {}).get("details", {}).get("cost_charged_bps")
    if charged is not None and abs(charged) < 1e-9:
        return True
    for name in ("purge_test", "time_split_test", "expanding_refit_test", "oos_test"):
        r = d.get(name)
        if name == "oos_test" and r and not r["details"].get("n_trials"):
            continue  # nothing searched: reporting from another date is not a flaw
        if r and r["before"] is not None and r["after"] is not None:
            if abs(r["before"] - r["after"]) > 1e-9:
                return True
    return False


def evidence_baseline(items: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """How far a fixed rule gets from the evidence alone, without reading the code: flawed if
    the truncation test fires, the code charges no cost, or a diagnostic that only fixes a
    detail changes the result (``oos_test`` only for strategies that searched parameters).
    The trained auditor must beat this; the paper reports it."""
    items = list(items)
    hits = [(_baseline_says_flawed(it) == (it["verdict"] == "flawed")) for it in items]
    per_type: dict[str, list[bool]] = defaultdict(list)
    for it, ok in zip(items, hits, strict=True):
        per_type["+".join(it["injected"])].append(ok)
    return {
        "accuracy": sum(hits) / max(len(hits), 1),
        "by_injected_flaw": {k: round(sum(v) / len(v), 3) for k, v in sorted(per_type.items())},
    }
