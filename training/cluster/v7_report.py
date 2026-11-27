"""The v7 checks (v7_negatives_plan.md, step 4 "What to look for" and the step 5 condition).

    python v7_report.py --runs ./sft-v7-eval                        # SFT v7: writes gate.json
    python v7_report.py --runs ./grpo-v7-eval --compare ./sft-v7-eval   # GRPO v7 vs SFT v7

Reads an ``eval_auditor.py`` output folder (files ``<prefix>*``, default ``sft_``) and reports:

* **real notebooks** (all 121 = the 29 re-labelled + the 92 new; and the 80 that trade):
  micro F1, precision and recall over flaw types, scored as ``scripts/real_table.py`` does
  (its functions, from the bundle), against GRPO v6 (32% / 27% on all 121) and the untrained
  model (43% / 41%);
* **notebooks flagged among the 41 that do not trade** (v6: 34 of 38 in the new set);
* **held-out negatives** (the val split of ``neg-v1``, never trained on): false alarms;
* **synthetic test with tools**: accuracy (v6 89%), false alarms (v6 6%), detection (v6 83%).

The gate for GRPO (step 5: "only if real-notebook precision improves without wrecking the
synthetic test"): precision on all 121 above v6's, and accuracy, detection and false alarms
on the synthetic test within the margins below. Writes ``<runs>/v7_report.json``, ``.md`` and
``<runs>/gate.json`` (``run_grpo.sh`` refuses to start unless it passes). With ``--compare``
it also prints the differences to that run (step 5: does GRPO bring the over-flagging back?).
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

from cluster_common import HERE

# references from report/tables/real_v2.json and the design notes (2026-11-02, 2026-11-10)
V6 = {"real_micro_f1": 0.321, "real_precision": 0.267, "test_accuracy": 0.89,
      "test_false_alarm": 0.06, "test_detection": 0.83, "nontrading_flagged_new": "34/38"}  # fmt: skip
UNTRAINED = {"real_micro_f1": 0.431, "real_precision": 0.407}


def _real_table(work: Path):
    spec = importlib.util.spec_from_file_location("real_table", work / "scripts" / "real_table.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def real_metrics(work: Path, runs: Path, prefix: str) -> dict | None:
    if not (work / "scripts" / "real_table.py").exists():
        print("no scripts/real_table.py in the bundle (an old build): rebuild it with pack_bundle.py")
        return None
    rt = _real_table(work)
    labels, sets = [], []
    for name, f in (("recheck", "audited29_recheck.csv"), ("new", "audited_v2.csv")):
        path = work / "data" / "real" / f
        if not path.exists():
            print(f"no labels {path}: rebuild the bundle with pack_bundle.py")
            return None
        rows = list(csv.DictReader(path.open(encoding="utf-8")))
        labels += rows
        sets += [name] * len(rows)
    recs29 = rt.read_runs(runs / f"{prefix}audited_code_only.jsonl")
    recs92 = rt.read_runs(runs / f"{prefix}real2_code_only.jsonl")
    if not recs29 and not recs92:
        return None
    golds = [rt.gold(lab) for lab in labels]
    preds, verdicts = [], []
    for lab, s in zip(labels, sets):
        recs = recs29 if s == "recheck" else recs92
        key = rt._safe(lab["path"])
        rec = next((r for p, r in recs.items() if p.endswith(key)), None)
        preds.append(rt.predictions([lab], recs)[0])
        verdicts.append(((rec or {}).get("answer") or {}).get("verdict") if rec else None)
    trades = [lab["simulates_pnl"] == "True" for lab in labels]
    out = {}
    for name, keep in (("all", lambda i: True), ("trading", lambda i: trades[i]),
                       ("new 92", lambda i: sets[i] == "new")):  # fmt: skip
        idx = [i for i in range(len(labels)) if keep(i) and preds[i] is not None]
        if not idx:
            continue
        sc = rt.scores(golds, preds, idx)
        lo, hi = rt.boot(golds, preds, idx, "micro_f1")
        out[name] = {"notebooks": len(idx), "micro_f1": sc["micro_f1"], "micro_f1_ci": [lo, hi],
                     "precision": sc["micro_precision"], "recall": sc["micro_recall"],
                     "per_type_f1": {t: sc[t]["f1"] for t in rt.TYPES}}  # fmt: skip
    for name, keep in (("nontrading_flagged_all", lambda i: True),
                       ("nontrading_flagged_new", lambda i: sets[i] == "new")):  # fmt: skip
        idx = [i for i in range(len(labels)) if keep(i) and not trades[i] and preds[i] is not None]
        out[name] = f"{sum(verdicts[i] == 'flawed' for i in idx)}/{len(idx)}"
    return out


def synthetic(runs: Path, prefix: str) -> dict:
    out = {}
    for mode in ("test_tools", "test_code_only", "fund_test_tools", "fund_pl_tools"):
        f = runs / f"{prefix}{mode}.summary.json"
        if f.exists():
            s = json.loads(f.read_text())
            out[mode] = {k: s.get(k) for k in ("episodes", "verdict_accuracy", "false_alarm_rate",
                                               "detection_rate", "macro_f1", "mean_reward")}  # fmt: skip
    return out


def report(runs: Path, prefix: str, work: Path) -> dict:
    neg = runs / f"{prefix}neg_val.negatives.json"
    return {"runs": str(runs), "prefix": prefix,
            "real": real_metrics(work, runs, prefix),
            "negatives_val": json.loads(neg.read_text()) if neg.exists() else None,
            "synthetic": synthetic(runs, prefix)}  # fmt: skip


def gate(rep: dict, args) -> dict:
    reasons, ok = [], True
    real = (rep["real"] or {}).get("all")
    test = rep["synthetic"].get("test_tools")
    if real is None or real["precision"] is None:
        ok = False
        reasons.append("no real-notebook results (suites audited and real2)")
    elif real["precision"] <= V6["real_precision"]:
        ok = False
        reasons.append(f"real precision {real['precision']:.0%} not above GRPO v6's "
                       f"{V6['real_precision']:.0%}")  # fmt: skip
    else:
        reasons.append(f"real precision {real['precision']:.0%} > v6 {V6['real_precision']:.0%}")
    if test is None:
        ok = False
        reasons.append("no synthetic test with tools (suite test_tools)")
    else:
        for key, bound, worse in (("verdict_accuracy", args.min_accuracy, lambda v, b: v < b),
                                  ("detection_rate", args.min_detection, lambda v, b: v < b),
                                  ("false_alarm_rate", args.max_false_alarm, lambda v, b: v > b)):  # fmt: skip
            v = test.get(key)
            if v is None or worse(v, bound):
                ok = False
                reasons.append(f"synthetic {key} {v} outside {bound}")
            else:
                reasons.append(f"synthetic {key} {v:.0%} ok (bound {bound:.0%})")
        det = test.get("detection_rate")
        if det is not None and det < args.min_detection:
            reasons.append("detection dropped: the plan's remedy is fewer negatives (150 instead "
                           "of 300), then SFT again")  # fmt: skip
    return {"pass": ok, "reasons": reasons}


def pct(v) -> str:
    return "–" if v is None else f"{v:.0%}"


def markdown(rep: dict, other: dict | None, g: dict | None) -> str:
    lines = [f"# v7 report: `{rep['runs']}` (`{rep['prefix']}`)", ""]
    real = rep["real"] or {}
    lines += ["## Real notebooks (code only)", "",
              "| set | notebooks | micro F1 [95% CI] | precision | recall |", "|---|---|---|---|---|"]
    for name in ("all", "trading", "new 92"):
        r = real.get(name)
        if r:
            lo, hi = r["micro_f1_ci"]
            lines.append(f"| {name} | {r['notebooks']} | {pct(r['micro_f1'])} [{pct(lo)}–{pct(hi)}] "
                         f"| {pct(r['precision'])} | {pct(r['recall'])} |")  # fmt: skip
    lines += ["", f"References on all 121: GRPO v6 {pct(V6['real_micro_f1'])} / "
              f"{pct(V6['real_precision'])} (F1 / precision), untrained "
              f"{pct(UNTRAINED['real_micro_f1'])} / {pct(UNTRAINED['real_precision'])}.", "",
              f"Flagged among the notebooks that do not trade: all {real.get('nontrading_flagged_all')}, "
              f"new set {real.get('nontrading_flagged_new')} (v6: {V6['nontrading_flagged_new']}).", ""]  # fmt: skip
    neg = rep["negatives_val"]
    if neg:
        lines += ["## Held-out negatives (neg-v1 val, never trained on)", "",
                  f"Flagged {neg['flagged']} of {neg['episodes']} (false alarms "
                  f"{pct(neg['false_alarm_rate'])}); by kind {neg['flagged_by_kind']}; flaw types "
                  f"named {neg['flaw_types_named']}.", ""]  # fmt: skip
    lines += ["## Synthetic test", "", "| mode | episodes | accuracy | false alarms | detection | macro F1 |",
              "|---|---|---|---|---|---|"]  # fmt: skip
    for mode, s in rep["synthetic"].items():
        lines.append(f"| {mode} | {s['episodes']} | {pct(s['verdict_accuracy'])} | "
                     f"{pct(s['false_alarm_rate'])} | {pct(s['detection_rate'])} | {pct(s['macro_f1'])} |")
    lines += ["", f"GRPO v6 with tools: accuracy {pct(V6['test_accuracy'])}, false alarms "
              f"{pct(V6['test_false_alarm'])}, detection {pct(V6['test_detection'])}.", ""]  # fmt: skip
    if other:
        lines += [f"## Compared with `{other['runs']}`", ""]
        for name in ("all", "trading"):
            a, b = (other["real"] or {}).get(name), real.get(name)
            if a and b:
                lines.append(f"- real {name}: precision {pct(a['precision'])} -> {pct(b['precision'])}, "
                             f"micro F1 {pct(a['micro_f1'])} -> {pct(b['micro_f1'])}")  # fmt: skip
        lines.append(f"- non-trading flagged: {(other['real'] or {}).get('nontrading_flagged_all')} -> "
                     f"{real.get('nontrading_flagged_all')}")  # fmt: skip
        if other["negatives_val"] and neg:
            lines.append(f"- held-out negatives flagged: {other['negatives_val']['flagged']} -> {neg['flagged']}")
        a, b = other["synthetic"].get("test_tools"), rep["synthetic"].get("test_tools")
        if a and b:
            lines.append(f"- synthetic with tools: accuracy {pct(a['verdict_accuracy'])} -> "
                         f"{pct(b['verdict_accuracy'])}, detection {pct(a['detection_rate'])} -> "
                         f"{pct(b['detection_rate'])}")  # fmt: skip
        lines.append("")
    if g:
        lines += [f"## GRPO gate: {'PASS' if g['pass'] else 'FAIL'}", ""] + [f"- {r}" for r in g["reasons"]]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="an eval_auditor.py output folder")
    ap.add_argument("--prefix", default="sft_", help="file prefix of the model to report")
    ap.add_argument("--compare", default=None, metavar="RUNS[:PREFIX]",
                    help="another evaluation to compare with (e.g. SFT v7 when reporting GRPO v7)")
    ap.add_argument("--work", default=str(HERE / "work"), help="the evaluation's repo copy")
    ap.add_argument("--min-accuracy", type=float, default=0.84, help="synthetic, with tools (v6 89%%)")
    ap.add_argument("--min-detection", type=float, default=0.73, help="synthetic, with tools (v6 83%%)")
    ap.add_argument("--max-false-alarm", type=float, default=0.15, help="synthetic, with tools (v6 6%%)")
    ap.add_argument("--no-gate", action="store_true", help="report only (e.g. for the GRPO output)")
    args = ap.parse_args()

    runs, work = Path(args.runs).resolve(), Path(args.work).resolve()
    rep = report(runs, args.prefix, work)
    other = None
    if args.compare:
        path, _, pre = args.compare.partition(":")
        other = report(Path(path).resolve(), pre or "sft_", work)
    g = None if args.no_gate else gate(rep, args)
    rep["gate"] = g
    (runs / "v7_report.json").write_text(json.dumps({"report": rep, "compare": other}, indent=1,
                                                    default=str) + "\n")  # fmt: skip
    md = markdown(rep, other, g)
    (runs / "v7_report.md").write_text(md, encoding="utf-8")
    if g is not None:
        (runs / "gate.json").write_text(json.dumps(g, indent=1) + "\n")
    print(md)


if __name__ == "__main__":
    main()
