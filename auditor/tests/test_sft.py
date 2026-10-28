"""Auditor SFT data (auditor.sft): splits, prompts, targets, scoring and baselines."""

import copy
import importlib.util
import json
import math
import re
from pathlib import Path

import pytest

from auditor.contracts import DIAGNOSTICS, FLAW_TYPES, audit_output_errors
from auditor.data import synthetic_prices
from auditor.inject import COMBINATIONS, Degenerate, make_pair
from auditor.sft import format as fmt
from auditor.sft import splits
from auditor.sft.baselines import always_clean, evidence_rule
from auditor.sft.score import aggregate, parse_output, prompt_diagnostics, score
from auditor.templates import TEMPLATES
from auditor.universe import ALL_TICKERS

CASES = [
    ("ma_crossover", ("COSTS_MISSING",)),
    ("momentum", ("HINDSIGHT_UNIVERSE",)),
    ("ma_crossover", ("IN_SAMPLE_REPORT",)),
    ("pairs_zscore", ("FULL_SAMPLE_FIT",)),
    ("ml_logistic", ("SHUFFLED_CV",)),
    ("ml_logistic", ("FWD_LABEL_OVERLAP",)),
    ("zscore_reversion", ("LOOKAHEAD_SHIFT",)),
    ("reversal", ("SAME_BAR_FILL",)),
    ("reversal", ("COSTS_MISSING", "SAME_BAR_FILL")),
]


@pytest.fixture(scope="module")
def items():
    prices = synthetic_prices(ALL_TICKERS, n_days=5300, start="2005-01-03", seed=1)
    out = []
    for name, flaws in CASES:
        for seed in range(20):
            try:
                out += make_pair(TEMPLATES[name], flaws, seed, prices).items()
                break
            except Degenerate:
                continue
        else:
            raise RuntimeError(f"no usable {name} {flaws}")
    return json.loads(json.dumps(out))  # as read back from items.jsonl


@pytest.fixture(scope="module")
def examples(items):
    return [fmt.example(it, splits.split_of(it)) for it in items]


# ------------------------------------------------------------------ splits and plan


def test_split_is_by_template_and_keeps_pairs_together(items):
    for it in items:
        s = splits.split_of(it)
        assert (s == "test") == (it["template"] in splits.TEST_TEMPLATE_NAMES)
        assert s in ("train", "val", "test")
    by_pair = {}
    for it in items:
        by_pair.setdefault(it["pair_id"], set()).add(splits.split_of(it))
    assert all(len(v) == 1 for v in by_pair.values())
    splits.check_coverage(TEMPLATES)  # every flaw type has train and test templates


def test_plan_reaches_the_targets_per_flaw_type():
    plan = splits.plan_cells(TEMPLATES, COMBINATIONS)
    # the sft-v2 plan covers the auditor templates; PUBLICATION_LAG comes from the pipeline's
    # fundamental templates (scripts/generate_fundamental_pairs.py, fund-v1)
    hosted = [f for f in FLAW_TYPES if any(f in t.bug_types for t in TEMPLATES.values())]
    totals = {"train": dict.fromkeys(hosted, 0), "test": dict.fromkeys(hosted, 0)}
    combos = {"train": 0, "test": 0}
    for (name, flaws), n in plan.items():
        split = splits.template_split(name, TEMPLATES[name].family)
        if len(flaws) == 1:
            totals[split][flaws[0]] += n
        else:
            combos[split] += n
    for split, target in splits.TARGET_PAIRS.items():
        for flaw, n in totals[split].items():
            assert target <= n < target + len(TEMPLATES), (split, flaw, n)
        share = combos[split] / sum(totals[split].values())
        assert 0.08 < share < 0.15, (split, share)
    assert all(set(flaws) <= set(TEMPLATES[name].bug_types) for name, flaws in plan)


# ------------------------------------------------------------------ prompt and target


def test_targets_pass_the_contract_and_follow_the_labels(items, examples):
    for it, ex in zip(items, examples, strict=True):
        t = ex["target"]
        assert audit_output_errors(t, it["n_lines"]) == []
        assert t["verdict"] == it["verdict"]
        assert {f["flaw_type"]: (f["line"], f["severity"]) for f in t["findings"]} == {
            f["flaw_type"]: (f["line"], f["severity"]) for f in it["findings"]
        }
        assert t["trust_grade"] == fmt.trust_grade([f["severity"] for f in it["findings"]])


def test_every_target_number_is_in_the_prompt(examples):
    """Evidence copies the cited diagnostic as shown in the prompt (same rounding), and the
    explanation only uses numbers from the prompt."""
    for ex in examples:
        diags = prompt_diagnostics(ex["prompt"])
        prompt_numbers = set(re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", ex["prompt"]))
        for f in ex["target"]["findings"]:
            ev = f["evidence"]
            d = diags[ev["diagnostic"]]
            for k, v in ev.items():
                if k != "diagnostic":
                    assert d[k] == v, (ex["id"], k)
            for num in re.findall(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", f["explanation"]):
                assert num in prompt_numbers, (ex["id"], num, f["explanation"])
        assert score(ex["target"], ex)["grounded"]


def test_prompts_carry_no_labels(items, examples):
    for it, ex in zip(items, examples, strict=True):
        p = ex["prompt"]
        assert not [f for f in FLAW_TYPES if f in p]
        assert it["pair_id"] not in p and it["id"] not in p
        for key in ("injected", "variant", "severity", '"rule"', "NO_COST_FORM"):
            assert key not in p, (ex["id"], key)
    # a pair's two prompts list the same diagnostics in the same (fixed) order: neither their
    # presence nor their order is a label (the generator stores the measuring one first)
    by_pair = {}
    for it, ex in zip(items, examples, strict=True):
        names = list(prompt_diagnostics(ex["prompt"]))
        assert names == [n for n in DIAGNOSTICS if n in it["diagnostics"]]
        by_pair.setdefault(ex["meta"]["pair_id"], []).append(names)
    assert all(a == b for a, b in by_pair.values())
    flawed = [it for it in items if it["role"] == "flawed" and it["findings"][0]["diagnostic"]
              != "truncation_test"]  # fmt: skip
    assert any(next(iter(it["diagnostics"])) != "shift_test" for it in flawed)  # stored order


def test_code_is_numbered_like_the_labels(items, examples):
    for it, ex in zip(items, examples, strict=True):
        code = ex["prompt"].split("```python\n", 1)[1].split("\n```", 1)[0].splitlines()
        assert len(code) == it["n_lines"]
        for i, (shown, orig) in enumerate(zip(code, it["code"].splitlines(), strict=True), 1):
            num, _, text = shown.partition("| ")
            assert int(num) == i and text == orig


def test_rounding_and_trust_grade_rules():
    assert fmt.r4(0.123456) == 0.1235 and fmt.r4(-2.19e-13) == 0.0 and fmt.r4(12345.6) == 12350.0
    assert fmt.r4({"a": [1.23456, None, 7]}) == {"a": [1.235, None, 7]}
    assert fmt.r4(math.inf) is None and fmt.r4(True) is True
    cases = {(): "A", ("low",): "B", ("low", "medium"): "C", ("medium", "medium"): "D",
             ("low", "high"): "F", ("high", "medium", "medium"): "F"}  # fmt: skip
    for sev, grade in cases.items():
        assert fmt.trust_grade(list(sev)) == grade


def test_messages_round_trip(examples):
    ex = examples[0]
    msgs = fmt.messages(ex)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
    assert parse_output(msgs[2]["content"]) == ex["target"]


# ------------------------------------------------------------------ scoring


def test_the_target_scores_perfectly_and_errors_are_caught(examples):
    agg = aggregate([score(ex["target"], ex) for ex in examples])
    assert agg["verdict_accuracy"] == 1 and agg["valid_rate"] == 1 and agg["macro_f1"] == 1
    assert agg["localization_accuracy"] == 1 and agg["severity_accuracy"] == 1
    assert agg["false_alarm_rate"] == 0 and agg["grounded_rate"] == 1

    ex = next(e for e in examples if e["target"]["verdict"] == "flawed")
    wrong = copy.deepcopy(ex["target"])
    f = wrong["findings"][0]
    inside = {ln for lo, hi in ex["meta"]["line_spans"][f["flaw_type"]] for ln in range(lo, hi + 1)}
    f["line"] = next(ln for ln in range(1, ex["meta"]["n_lines"] + 1) if ln not in inside)
    f["evidence"]["before"] = 123.456  # a number not in the prompt
    s = score(wrong, ex)
    assert s["verdict_correct"] and not s["line_correct"][f["flaw_type"]]
    assert not s["grounded"]
    bad = score(parse_output("not json"), ex)
    assert not bad["valid"] and not bad["verdict_correct"] and not bad["grounded"]
    assert parse_output('```json\n{"verdict": "clean"}\n```') == {"verdict": "clean"}


def test_scoring_cannot_be_gamed(examples):
    ex = next(e for e in examples if e["target"]["verdict"] == "flawed")
    good = ex["target"]["findings"][0]
    # the same flaw listed twice at different lines/severities: only the first one counts
    decoy = {**copy.deepcopy(good), "line": good["line"] + 1000, "severity": "low"}
    if good["severity"] == "low":
        decoy["severity"] = "high"
    two = {**ex["target"], "findings": [decoy, good]}
    s = score(two, ex)
    assert s["line_correct"] == {good["flaw_type"]: False}
    assert s["severity_correct"] == {good["flaw_type"]: False}
    # findings under a "clean" verdict still count as a false alarm on a clean item
    clean = next(e for e in examples if e["target"]["verdict"] == "clean")
    sneaky = {"verdict": "clean", "findings": [good], "trust_grade": "A"}
    assert score(sneaky, clean)["false_alarm"]
    # odd types from an unconstrained model do not crash scoring
    odd = {"verdict": "flawed", "findings": [{"flaw_type": ["X"], "line": "3",
                                              "evidence": {"diagnostic": {"a": 1}}}]}  # fmt: skip
    s = score(odd, ex)
    assert not s["valid"] and s["pred_types"] == [] and not s["grounded"]


def test_any_changed_line_of_the_flaw_counts(examples, items):
    """IN_SAMPLE_REPORT changes two slots (search and report): either is a correct line."""
    it = next(i for i in items if i["role"] == "flawed" and i["injected"] == ["IN_SAMPLE_REPORT"])
    ex = next(e for e in examples if e["id"] == it["id"])
    spans = ex["meta"]["line_spans"]["IN_SAMPLE_REPORT"]
    assert len(spans) == 2
    for lo, _ in spans:
        pred = copy.deepcopy(ex["target"])
        pred["findings"][0]["line"] = lo
        assert score(pred, ex)["line_correct"] == {"IN_SAMPLE_REPORT": True}


def test_aggregate_known_answer():
    def s(t, p, verdict_t, verdict_p):
        return {"valid": True, "verdict_correct": verdict_t == verdict_p,
                "target_verdict": verdict_t, "false_alarm": verdict_t == "clean" and
                verdict_p == "flawed", "true_types": t, "pred_types": p,
                "line_correct": {}, "severity_correct": {}, "grounded": True}  # fmt: skip

    agg = aggregate([
        s(["COSTS_MISSING"], ["COSTS_MISSING"], "flawed", "flawed"),  # tp
        s(["COSTS_MISSING"], [], "flawed", "clean"),  # fn
        s([], ["COSTS_MISSING"], "clean", "flawed"),  # fp, false alarm
        s([], [], "clean", "clean"),
    ])  # fmt: skip
    c = agg["per_type"]["COSTS_MISSING"]
    assert c["precision"] == 0.5 and c["recall"] == 0.5 and c["f1"] == 0.5
    assert agg["false_alarm_rate"] == 0.5 and agg["verdict_accuracy"] == 0.5


def test_baselines_give_valid_outputs(examples):
    for ex in examples:
        for fn in (always_clean, evidence_rule):
            out = fn(ex)
            assert audit_output_errors(out, ex["meta"]["n_lines"]) == []
    clean = [ex for ex in examples if ex["target"]["verdict"] == "clean"]
    assert all(evidence_rule(ex)["verdict"] == "clean" for ex in clean)  # no false alarms


# ------------------------------------------------------------------ the build script


def _builder():
    path = Path(__file__).resolve().parents[2] / "scripts" / "build_sft_data.py"
    spec = importlib.util.spec_from_file_location("build_sft_data", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_build_balances_test_and_refuses_leaks(items):
    b = _builder()
    data, extra = b.build(items, test_pairs=1)
    ids = [e["id"] for exs in data.values() for e in exs]
    assert len(ids) == len(set(ids))
    for split, exs in data.items():
        assert all(e["meta"]["split"] == split for e in exs)
    test_types = [e["meta"]["bug_type"] for e in data["test"] if e["meta"]["role"] == "flawed"]
    assert all(test_types.count(t) <= 1 for t in set(test_types) if "+" not in t)
    leaky = copy.deepcopy(items[:2])
    leaky[0]["code"] += "\n# COSTS_MISSING"
    leaky[0]["n_lines"] += 1
    with pytest.raises(ValueError, match="label leaks"):
        b.build(leaky, test_pairs=1)


def test_lookahead_the_truncation_test_missed_cites_the_shift_test(items):
    it = copy.deepcopy(
        next(i for i in items if i["role"] == "flawed" and i["injected"] == ["LOOKAHEAD_SHIFT"])
    )
    assert fmt.target(it)["findings"][0]["evidence"]["diagnostic"] == "truncation_test"
    it["diagnostics"]["truncation_test"]["after"] = 0.0  # e.g. code that never trades
    f = fmt.target(it)["findings"][0]
    assert f["evidence"]["diagnostic"] == "shift_test" and "Delaying" in f["explanation"]
