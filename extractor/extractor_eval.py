"""Score extractor outputs against gold, and the GRPO reward. Pure python, no GPU.

Metrics (per fact, gold = verified XBRL-matched fact; match key = (concept, period_end), or (concept, period_label) with key="period_label"):
  schema_valid_rate   output parses as {"facts":[...]} with well-typed fields
  value_recall        gold facts found with the right value (numeric match at PRINTED precision)
  precision           predicted facts that are value-correct
  unit_scale_error    among value-correct matches, share with wrong scale or unit
  scale_error_rate    gold facts where the printed number is right but the scale multiplier is wrong
  span_valid_rate     predicted spans that are verbatim in the excerpt AND contain the predicted number
  hallucination_rate  predicted facts NOT supported by their own span (span not in excerpt, or number not in span)
  extra_supported     predicted facts with no gold counterpart but a valid span (usually a gap in the gold labels)

    python extractor_eval.py --split val --predictions preds.jsonl      # preds: {"id": ..., "output": "<model text>"}
    python extractor_eval.py --split val --gold-as-pred                 # sanity check: must score perfectly
"""
import argparse
import json
from collections import defaultdict

from common import CONCEPTS, DATA
from filings import parse_number

REQUIRED = {"concept": str, "value": (int, float), "scale": int, "unit": str, "period_end": str, "source_span": str}
WEIGHTS = {"schema": 0.1, "value": 0.5, "unit_scale": 0.2, "span": 0.2, "halluc": 1.0}   # max reward 1.0, min -1.0


def parse_output(text: str):
    """-> (facts, error). Strict: any malformed fact invalidates the output."""
    try:
        obj = json.loads(text)
    except Exception:
        return None, "invalid_json"
    if not isinstance(obj, dict) or not isinstance(obj.get("facts"), list):
        return None, "bad_schema"
    for f in obj["facts"]:
        if not isinstance(f, dict):
            return None, "bad_schema"
        for k, t in REQUIRED.items():
            if k not in f or isinstance(f[k], bool) or not isinstance(f[k], t):
                return None, "bad_schema"
        if f["concept"] not in CONCEPTS or f["scale"] <= 0:
            return None, "bad_schema"
    return obj["facts"], None


def decimals(value, unit) -> int:
    s = repr(float(value))
    d = len(s.split(".")[1].rstrip("0")) if "." in s else 0
    return max(d, 2) if unit == "USD/shares" else d


def value_ok(pred, gold) -> bool:
    """Contract rule |value x scale - gold| <= 0.5 x scale at the printed precision (sign-insensitive magnitude + sign)."""
    tol = 0.5 * gold["scale"] * 10 ** (-decimals(gold["value"], gold["unit"]))
    return abs(pred["value"] * pred["scale"] - gold["value"] * gold["scale"]) <= tol + 1e-9


def supported(pred, prompt: str) -> bool:
    """The span is verbatim in the excerpt AND one of its cells is the predicted number as printed, sign included
    ("(9,447)" supports -9447, not 9447; decided 2026-10-30)."""
    span = pred["source_span"]
    if span not in prompt:
        return False
    nums = [parse_number(c)[0] for c in span.split(" | ")[1:]]
    return any(n is not None and abs(n - pred["value"]) < 1e-9 for n in nums)


def score_example(prompt: str, text: str, gold: list, key: str = "period_end"):
    """key: "period_end" (strict: concept + exact end date) or "period_label" (concept + fiscal period, e.g. FY2024:
    the number was read right even if a date was not). -> dict of counts for one example (report and reward)."""
    facts, err = parse_output(text)
    r = {"schema_valid": err is None, "error": err, "n_gold": len(gold), "n_pred": 0, "value_ok": 0, "unit_scale_ok": 0,
         "span_ok": 0, "unsupported": 0, "extra_supported": 0, "scale_errors": 0, "found": [], "missed": [], "wrong": []}
    if err:
        r["missed"] = [(g["concept"], g["period_end"]) for g in gold]
        return r
    gmap = {(g["concept"], g[key]): g for g in gold}
    seen = set()
    r["n_pred"] = len(facts)
    for p in facts:
        k = (p["concept"], p.get(key))
        sup = supported(p, prompt)
        r["unsupported"] += not sup
        if k in gmap and k not in seen:
            seen.add(k)
            g = gmap[k]
            if value_ok(p, g):
                r["value_ok"] += 1
                r["found"].append(k)
                us = p["scale"] == g["scale"] and p["unit"] == g["unit"]
                r["unit_scale_ok"] += us
                r["span_ok"] += sup
                if not us:
                    r["wrong"].append({"key": k, "why": "unit/scale", "pred": [p["value"], p["scale"], p["unit"]], "gold": [g["value"], g["scale"], g["unit"]]})
            else:
                same_print = abs(p["value"] - g["value"]) < 1e-9
                if same_print and p["scale"] != g["scale"]:
                    r["scale_errors"] += 1                       # right number as printed, wrong multiplier
                r["wrong"].append({"key": k, "why": "scale" if same_print and p["scale"] != g["scale"] else "value",
                                   "pred": [p["value"], p["scale"]], "gold": [g["value"], g["scale"]]})
        elif k not in gmap and sup:
            r["extra_supported"] += 1
    r["missed"] = [k for k in gmap if k not in seen]
    return r


def reward(prompt: str, text: str, gold: list, w: dict = WEIGHTS) -> float:
    """GRPO reward in [-1, 1]: schema + value + unit/scale + span, minus a penalty for numbers unsupported by their span."""
    s = score_example(prompt, text, gold)
    if not s["schema_valid"]:
        return -1.0
    n = max(1, s["n_gold"])
    pos = (w["value"] * s["value_ok"] + w["unit_scale"] * s["unit_scale_ok"] + w["span"] * s["span_ok"]) / n
    return w["schema"] + pos - w["halluc"] * min(1.0, s["unsupported"] / n)


def evaluate(examples: list, outputs: dict, max_errors: int = 200, key: str = "period_end"):
    tot = defaultdict(int)
    per_concept = defaultdict(lambda: [0, 0])
    errors = []
    for ex in examples:
        gold = ex["target"]["facts"]
        s = score_example(ex["prompt"], outputs.get(ex["id"], ""), gold, key=key)
        tot["examples"] += 1
        tot["schema_valid"] += s["schema_valid"]
        for k in ("n_gold", "n_pred", "value_ok", "unit_scale_ok", "span_ok", "unsupported", "extra_supported", "scale_errors"):
            tot[k] += s[k]
        for g in gold:
            per_concept[g["concept"]][1] += 1
        for c, _ in s["found"]:
            per_concept[c][0] += 1
        if len(errors) < max_errors and (s["missed"] or s["wrong"] or s["unsupported"] or s["error"]):
            errors.append({"id": ex["id"], "error": s["error"], "missed": s["missed"], "wrong": s["wrong"], "unsupported": s["unsupported"]})
    d = lambda a, b: a / b if b else 0.0
    rep = {"examples": tot["examples"], "schema_valid_rate": d(tot["schema_valid"], tot["examples"]),
           "value_recall": d(tot["value_ok"], tot["n_gold"]), "precision": d(tot["value_ok"], tot["n_pred"]),
           "unit_scale_error": 1 - d(tot["unit_scale_ok"], tot["value_ok"]) if tot["value_ok"] else 0.0,
           "scale_error_rate": d(tot["scale_errors"], tot["n_gold"]),
           "span_valid_rate": 1 - d(tot["unsupported"], tot["n_pred"]) if tot["n_pred"] else 0.0,
           "hallucination_rate": d(tot["unsupported"], tot["n_pred"]),
           "extra_supported_per_example": d(tot["extra_supported"], tot["examples"]),
           "per_concept_recall": {c: round(a / b, 3) for c, (a, b) in sorted(per_concept.items())}}
    return rep, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val", help="val | test_main | test_known_company | train")
    ap.add_argument("--suffix", default="_final")
    ap.add_argument("--predictions")
    ap.add_argument("--gold-as-pred", action="store_true")
    a = ap.parse_args()
    exs = [json.loads(l) for l in (DATA / "extractor" / f"{a.split}{a.suffix}.jsonl").open(encoding="utf-8")]
    if a.gold_as_pred:
        outputs = {e["id"]: json.dumps({"facts": e["target"]["facts"]}) for e in exs}
    else:
        outputs = {j["id"]: j["output"] for j in map(json.loads, open(a.predictions, encoding="utf-8"))}
    rep, errors = evaluate(exs, outputs)
    out = DATA / "extractor" / f"eval_{a.split}{'_goldcheck' if a.gold_as_pred else ''}"
    out.with_suffix(".json").write_text(json.dumps(rep, indent=2))
    out.with_suffix(".errors.jsonl").write_text("".join(json.dumps(e) + "\n" for e in errors))
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rep.items() if k != "per_concept_recall"}, indent=2))
    print("per-concept recall:", rep["per_concept_recall"])
    print(f"wrote {out.with_suffix('.json').name} and {out.with_suffix('.errors.jsonl').name} (first {len(errors)} problem examples)")


if __name__ == "__main__":
    main()