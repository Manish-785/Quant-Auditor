"""The auditor's results table for the report, from the evaluation runs in ``runs/``.

    python scripts/results_table.py [--runs runs] [--out report/tables/results]

Reads every run folder listed in ``MODELS`` (or ``--models runs/x:prefix:label ...``): the
``<prefix>test_tools`` / ``<prefix>test_code_only`` episodes written by
``scripts/run_agent.py`` (prefix ``""`` = the untrained model, ``"sft_"`` = the adapter the
evaluation notebook served) and ``<prefix>audited_score.json`` from
``scripts/score_real_audit.py``. Missing files leave empty cells. Standard library only, so
it runs anywhere the run folders are.

Metrics are recomputed from the episodes (not copied from the summaries), so every row uses
the same definitions: verdict accuracy, false-alarm rate (clean items called flawed),
detection rate (flawed items called flawed), macro F1 over flaw types, line and severity
accuracy (over correctly named flaws), share of valid answers, tool calls per episode, mean
reward with the evaluation's call cost. Each row also gets the fingerprint of the items it
was scored on (``items``): rows are only comparable when it matches (the first SFT round
was evaluated on the gen-v1 test items, without the library-style templates).

Uncertainty: 95% bootstrap intervals for accuracy, false alarms, detection and reward
(pairs resampled, so a flawed item and its clean control stay together), and paired
differences of the last model against each earlier one on the same pairs.

The fundamental (pipeline) items are also scored with survivorship findings not counted
(``*_nosurv``): their company list is a list of survivors, which the labels leave out.

Writes ``<out>.md`` (a main table, a per-flaw-type recall table, paired differences, the 29
audited notebooks) and ``<out>.csv``, and prints the markdown.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# (folder in runs/, file prefix, label), in the order of the table
MODELS = [
    ("rules", "rules_", "Fixed rules (no model)"),  # code only: auditor/env/rules.py
    ("kaggle-sft-v3", "", "Untrained Qwen3-4B"),
    ("kaggle-sft", "sft_", "SFT round 1 (traj-v2)"),
    ("kaggle-sft-v3", "sft_", "SFT round 2 (traj-v3)"),
    ("kaggle-sft-v4", "sft_", "SFT round 3 (traj-v4)"),
    ("kaggle-grpo-v1-eval", "sft_", "GRPO run 2 (45 steps)"),
    ("kaggle-frontier", "frontier_", "Claude Sonnet 5.5, prompted (same tools)"),
    ("kaggle-grpo-v2-eval", "sft_", "GRPO v5 (traj-v5 SFT + 34 steps)"),
    ("kaggle-grpo-v6-eval", "", "Untrained Qwen3-4B (v6 prompt and tools)"),
    # last row: the paired differences compare it with every row above
    ("kaggle-grpo-v6-eval", "sft_", "GRPO v6 (traj-v6 SFT + 54 steps)"),
]
MODES = ("test_tools", "test_code_only", "fund_test_tools", "fund_test_code_only",
         "fund_pl_tools", "fund_pl_code_only")
# the fundamental family's company list is a list of survivors (every company has prices to
# 2025: auditor/fundamentals.py), a survivorship bias both items of a pair share and the labels
# leave out; these modes score the same episodes with HINDSIGHT_UNIVERSE findings not counted
NEUTRAL = {"fund_test_tools_nosurv": "fund_test_tools",
           "fund_test_code_only_nosurv": "fund_test_code_only",
           "fund_pl_tools_nosurv": "fund_pl_tools", "fund_pl_code_only_nosurv": "fund_pl_code_only"}
ALL_MODES = MODES + tuple(NEUTRAL)
SURVIVORSHIP = "HINDSIGHT_UNIVERSE"
TYPES = ("COSTS_MISSING", "SAME_BAR_FILL", "LOOKAHEAD_SHIFT", "FWD_LABEL_OVERLAP", "SHUFFLED_CV",
         "FULL_SAMPLE_FIT", "HINDSIGHT_UNIVERSE", "IN_SAMPLE_REPORT", "PUBLICATION_LAG")  # fmt: skip
CALL_COST = 0.05  # the evaluation reward (auditor.env.score.reward)


def _read(path: Path) -> list[dict]:
    """Episodes of a run, one per id (the last line wins: a resumed run re-writes the
    episodes that failed at the endpoint)."""
    if not path.exists():
        return []
    recs = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            recs[str(r.get("id"))] = r
    return list(recs.values())


def _rate(num: float, den: float) -> float | None:
    return round(num / den, 3) if den else None


def _reward(s: dict) -> float:
    if not s.get("valid"):
        return -1.0 - CALL_COST * s.get("n_calls", 0)
    r = 1.0 if s["verdict_correct"] else 0.0
    r -= 2.0 if s.get("false_alarm") else 0.0
    t, p = set(s.get("true_types", [])), set(s.get("pred_types", []))
    r += 0.5 * len(t & p) - 0.5 * len(p - t)
    r += 0.25 * sum(s.get("line_correct", {}).values())
    r += 0.25 * sum(s.get("severity_correct", {}).values())
    r -= 0.0 if s.get("grounded", True) else 0.5
    return r - CALL_COST * s.get("n_calls", 0)


BOOT = 2000  # bootstrap resamples (pairs resampled, so a flawed item and its control stay together)
HEADLINE = {
    "accuracy": lambda ss: sum(s["verdict_correct"] for s in ss) / len(ss),
    "false_alarms": lambda ss: (sum(bool(s.get("false_alarm")) for s in ss if s["target_verdict"] == "clean")
                                / max(1, sum(s["target_verdict"] == "clean" for s in ss))),
    "detection": lambda ss: (sum(s["verdict_correct"] for s in ss if s["target_verdict"] == "flawed")
                             / max(1, sum(s["target_verdict"] == "flawed" for s in ss))),
    "reward": lambda ss: sum(_reward(s) for s in ss) / len(ss),
}  # fmt: skip


def _pair_of(record_id: str) -> str:
    return str(record_id).rsplit(":", 1)[0]


def _by_pair(records: list[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        if r.get("score"):
            out[_pair_of(r["id"])].append(r["score"])
    return out


def bootstrap_ci(records: list[dict], seed: int = 0) -> dict[str, tuple[float, float]]:
    """95% intervals of the headline metrics, resampling pairs."""
    import random

    pairs = _by_pair(records)
    keys = sorted(pairs)
    if not keys:
        return {}
    rng = random.Random(seed)
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOT):
        ss = [s for k in rng.choices(keys, k=len(keys)) for s in pairs[k]]
        for name, fn in HEADLINE.items():
            draws[name].append(fn(ss))
    return {n: (sorted(v)[int(0.025 * BOOT)], sorted(v)[int(0.975 * BOOT) - 1]) for n, v in draws.items()}


def paired_difference(a: list[dict], b: list[dict], seed: int = 0) -> dict[str, tuple]:
    """``b - a`` on the pairs both runs scored: the difference and its 95% interval
    (pairs resampled together in both runs), and the share of resamples above 0."""
    import random

    pa, pb = _by_pair(a), _by_pair(b)
    keys = sorted(set(pa) & set(pb))
    if not keys:
        return {}
    rng = random.Random(seed)
    out = {}
    draws: dict[str, list[float]] = defaultdict(list)
    for _ in range(BOOT):
        pick = rng.choices(keys, k=len(keys))
        sa = [s for k in pick for s in pa[k]]
        sb = [s for k in pick for s in pb[k]]
        for name, fn in HEADLINE.items():
            draws[name].append(fn(sb) - fn(sa))
    full_a = [s for k in keys for s in pa[k]]
    full_b = [s for k in keys for s in pb[k]]
    for name, fn in HEADLINE.items():
        v = sorted(draws[name])
        out[name] = (fn(full_b) - fn(full_a), v[int(0.025 * BOOT)], v[int(0.975 * BOOT) - 1],
                     sum(x > 0 for x in v) / BOOT)  # fmt: skip
    return out


def without_survivorship(records: list[dict]) -> list[dict]:
    """The episodes rescored as if their HINDSIGHT_UNIVERSE findings were not there (only for
    items that do not carry that flaw): a clean item is a false alarm only if another flaw is
    named, a flawed item is detected only if another flaw is named."""
    out = []
    for r in records:
        s = r.get("score")
        if not s or SURVIVORSHIP in s.get("true_types", []):
            out.append(r)
            continue
        s = dict(s)
        pred = [t for t in s.get("pred_types", []) if t != SURVIVORSHIP]
        named = bool(pred)
        if s.get("valid"):
            if s["target_verdict"] == "clean":
                s["verdict_correct"], s["false_alarm"] = not named, named
            else:
                s["verdict_correct"] = bool(s["verdict_correct"]) and named
        s["pred_types"] = pred
        out.append({**r, "score": s})
    return out


def metrics(records: list[dict]) -> dict:
    """Headline metrics from scored episodes (``score`` from auditor.env.score)."""
    scores = [r["score"] for r in records if r.get("score")]
    if not scores:
        return {}
    clean = [s for s in scores if s["target_verdict"] == "clean"]
    flawed = [s for s in scores if s["target_verdict"] == "flawed"]
    tp, fp, fn = defaultdict(int), defaultdict(int), defaultdict(int)
    lines, sevs = [], []
    for s in scores:
        t, p = set(s.get("true_types", [])), set(s.get("pred_types", []))
        for f in t | p:
            tp[f] += f in t and f in p
            fp[f] += f in p and f not in t
            fn[f] += f in t and f not in p
        lines += list(s.get("line_correct", {}).values())
        sevs += list(s.get("severity_correct", {}).values())
    f1 = []
    for f in TYPES:
        if tp[f] + fn[f]:
            prec = tp[f] / (tp[f] + fp[f]) if tp[f] + fp[f] else 0.0
            rec = tp[f] / (tp[f] + fn[f])
            f1.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    ids = sorted(str(r.get("id")) for r in records)
    return {
        "n": len(scores),
        "items": hashlib.sha1("\n".join(ids).encode()).hexdigest()[:8],
        "accuracy": _rate(sum(s["verdict_correct"] for s in scores), len(scores)),
        "false_alarms": _rate(sum(bool(s.get("false_alarm")) for s in clean), len(clean)),
        "detection": _rate(sum(s["verdict_correct"] for s in flawed), len(flawed)),
        "macro_f1": round(sum(f1) / len(f1), 3) if f1 else None,
        "line": _rate(sum(lines), len(lines)),
        "severity": _rate(sum(sevs), len(sevs)),
        "valid": _rate(sum(bool(s.get("valid")) for s in scores), len(scores)),
        "grounded": _rate(sum(bool(s.get("grounded", True)) for s in scores if s.get("valid")),
                          sum(bool(s.get("valid")) for s in scores)),
        "calls": round(sum(s.get("n_calls", 0) for s in scores) / len(scores), 2),
        "reward": round(sum(_reward(s) for s in scores) / len(scores), 3),
        "recall": {f: _rate(tp[f], tp[f] + fn[f]) for f in TYPES if tp[f] + fn[f]},
    }


def audited(path: Path) -> dict:
    if not path.exists():
        return {}
    s = json.loads(path.read_text(encoding="utf-8"))["summary"]
    return {
        "answered": f"{s['answered']}/{s['notebooks']}",
        "agreement": s.get("verdict_agreement"),
        "flagged": f"{s.get('flagged')} (ref {s.get('ref_flawed')})",
        "costs_recall": s["costs"]["recall"], "costs_precision": s["costs"]["precision"],
        "fill_recall": s["fill"]["recall"], "fill_fpr": s["fill"]["false_positive_rate"],
        "leakage_recall": s["leakage"]["recall"], "leakage_fpr": s["leakage"]["false_positive_rate"],
    }  # fmt: skip


def _cell(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.0%}" if 0 <= v <= 1 else f"{v:+.2f}"
    return str(v)


def build(runs: Path, models: list[tuple[str, str, str]]) -> tuple[str, list[dict]]:
    rows = []
    for folder, prefix, label in models:
        row = {"model": label, "run": f"{folder}/{prefix or '(base)'}"}
        for mode in ALL_MODES:
            recs = _read(runs / folder / f"{prefix}{NEUTRAL.get(mode, mode)}.jsonl")
            if mode in NEUTRAL:
                recs = without_survivorship(recs)
            m = metrics(recs)
            if m:
                m["ci"] = bootstrap_ci(recs)
            row[mode] = m
            row[f"_{mode}_records"] = recs
        row["audited"] = audited(runs / folder / f"{prefix}audited_score.json")
        rows.append(row)

    out = ["# Auditor results", "",
           "Held-out test templates (`rsi_reversion` in both code styles, `low_vol`, "
           "`vol_target`, `ml_random_forest`), 108 episodes per mode. `items` fingerprints "
           "the episodes scored: compare rows with the same fingerprint.", ""]  # fmt: skip
    for mode, title in (("test_tools", "With tools (the code runs)"),
                        ("test_code_only", "Code only (reading, as for most real notebooks)"),
                        ("fund_test_tools", "Pipeline: held-out fundamental template, with tools"),
                        ("fund_test_code_only", "Pipeline: held-out fundamental template, code only"),
                        ("fund_test_tools_nosurv", "Pipeline, with tools, survivorship findings not "
                         "counted (the company list is a list of survivors, unlabelled)"),
                        ("fund_test_code_only_nosurv", "Pipeline, code only, survivorship findings "
                         "not counted"),
                        ("fund_pl_tools", "PUBLICATION_LAG, all 20 held-out pairs, with tools"),
                        ("fund_pl_code_only", "PUBLICATION_LAG, all 20 held-out pairs, code only"),
                        ("fund_pl_tools_nosurv", "PUBLICATION_LAG, 20 pairs, with tools, "
                         "survivorship findings not counted"),
                        ("fund_pl_code_only_nosurv", "PUBLICATION_LAG, 20 pairs, code only, "
                         "survivorship findings not counted")):  # fmt: skip
        if not any(r[mode] for r in rows):
            continue
        out += [f"## {title}", "",
                "| model | accuracy | false alarms | detection | macro F1 | line | severity "
                "| valid | grounded | calls | reward | items |", "|---" * 12 + "|"]  # fmt: skip
        for r in rows:
            m = r[mode]
            if not m:
                continue
            ci = m.get("ci", {})

            def with_ci(k, m=m, ci=ci):
                lo, hi = ci.get(k, (None, None))
                return _cell(m[k]) + (f" [{lo:.0%}–{hi:.0%}]" if lo is not None else "")

            cells = [with_ci("accuracy"), with_ci("false_alarms"), with_ci("detection")]
            cells += [_cell(m.get(k)) for k in ("macro_f1", "line", "severity", "valid", "grounded")]
            lo, hi = ci.get("reward", (None, None))
            rw = f"{m['reward']:+.2f}" + (f" [{lo:+.2f}, {hi:+.2f}]" if lo is not None else "")
            out.append(f"| {r['model']} | " + " | ".join(cells)
                       + f" | {m['calls']} | {rw} | {m['items']} |")  # fmt: skip
        out += ["", f"Recall by flaw type ({mode.replace('test_', '').replace('_nosurv', ', survivorship not counted').replace('_', ' ')}):", "",
                "| model | " + " | ".join(t.replace("_", " ").lower() for t in TYPES) + " |",
                "|---" * (len(TYPES) + 1) + "|"]  # fmt: skip
        for r in rows:
            if r[mode]:
                out.append(f"| {r['model']} | "
                           + " | ".join(_cell(r[mode]["recall"].get(t)) for t in TYPES) + " |")  # fmt: skip
        out.append("")
        comp = [r for r in rows if r[mode]]
        if len(comp) >= 2:
            last = comp[-1]
            out += [f"Paired differences, {last['model']} minus each earlier model on the same "
                    "pairs (95% bootstrap interval; P(>0) = share of resamples above zero):", "",
                    "| vs | accuracy | false alarms | detection | reward |", "|---" * 5 + "|"]  # fmt: skip
            for r in comp[:-1]:
                if r[mode]["items"] != last[mode]["items"]:
                    continue  # scored on other items: not comparable
                d = paired_difference(r[f"_{mode}_records"], last[f"_{mode}_records"])

                def fmt(name, pct, d=d):
                    v, lo, hi, p = d[name]
                    if pct:
                        return f"{v * 100:+.0f} pts [{lo * 100:+.0f}, {hi * 100:+.0f}] P(>0)={p:.2f}"
                    return f"{v:+.2f} [{lo:+.2f}, {hi:+.2f}] P(>0)={p:.2f}"

                out.append(f"| {r['model']} | {fmt('accuracy', True)} | "
                           f"{fmt('false_alarms', True)} | {fmt('detection', True)} | "
                           f"{fmt('reward', False)} |")  # fmt: skip
            out.append("")
    out += ["## The 29 hand-audited notebooks (code only)", "",
            "Reference: the hand audit's three columns (costs missing, same-bar fill, "
            "look-ahead/leakage); `scripts/score_real_audit.py`.", "",
            "| model | answered | verdict agreement | flagged flawed | costs recall | costs precision "
            "| fill recall | fill false-positive | leakage recall | leakage false-positive |",
            "|---" * 10 + "|"]  # fmt: skip
    for r in rows:
        a = r["audited"]
        if a:
            out.append(f"| {r['model']} | {a['answered']} | {_cell(a['agreement'])} | "
                       f"{a['flagged']} | " + " | ".join(_cell(a[k]) for k in (
                           "costs_recall", "costs_precision", "fill_recall", "fill_fpr",
                           "leakage_recall", "leakage_fpr")) + " |")  # fmt: skip
    return "\n".join(out) + "\n", rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="report/tables/results")
    ap.add_argument("--models", nargs="*", help="folder:prefix:label (prefix may be empty)")
    args = ap.parse_args()
    models = MODELS
    if args.models:
        models = [tuple(m.split(":", 2)) for m in args.models]  # type: ignore[misc]
    runs = Path(args.runs) if Path(args.runs).is_absolute() else ROOT / args.runs
    md, rows = build(runs, models)
    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    flat = []
    for r in rows:
        base = {"model": r["model"], "run": r["run"]}
        for mode in ALL_MODES:
            for k, v in r[mode].items():
                if k == "ci":
                    for name, (lo, hi) in v.items():
                        base[f"{mode}.{name}.ci_low"], base[f"{mode}.{name}.ci_high"] = lo, hi
                elif k != "recall":
                    base[f"{mode}.{k}"] = v
            for t, v in r[mode].get("recall", {}).items():
                base[f"{mode}.recall.{t}"] = v
        for k, v in r["audited"].items():
            base[f"audited.{k}"] = v
        flat.append(base)
    keys = list(dict.fromkeys(k for f in flat for k in f))
    with out.with_suffix(".csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    print(md)


if __name__ == "__main__":
    main()
