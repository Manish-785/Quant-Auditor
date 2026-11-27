"""Real-notebook results on all labelled notebooks, per flaw type (the design notes 9).

    python scripts/real_table.py [--out report/tables/real_v2]

Labels: ``data/real/audited_v2.csv`` (92 new notebooks) and ``data/real/audited29_recheck.csv``
(the 29 audited ones, labelled again under the same guide), both from
``scripts/merge_labels.py``: every flaw type is marked yes / no / unclear / n.a. for every
notebook, so precision can be scored for every type (the first audit allowed recall only).
Runs: each model's ``*audited_code_only.jsonl`` (the 29) and ``*real2_code_only.jsonl`` (the
92), code only, matched to labels by the notebook path.

Per flaw type: a notebook is positive if the label is yes, negative if no or n.a. (the flaw
cannot apply), and left out if unclear. Missing costs count only for notebooks that simulate
P&L. The model predicts a type if any of its findings names it; an unanswered notebook
predicts nothing. Reports precision, recall and F1 per type, micro F1 over all types,
"any flaw" agreement, 95% bootstrap intervals (notebooks resampled) and paired differences
against the last model on the same notebooks.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "runs"
# (label, run file prefix for the 29, run file prefix for the 92); the last row is compared
MODELS = [
    ("Fixed rules (no model)", "rules/rules_", "kaggle-real2-eval/rules_"),
    ("Untrained Qwen3-4B", "kaggle-grpo-v6-eval/", "kaggle-real2-eval/"),
    ("Claude Sonnet 5.5, prompted", "kaggle-frontier/frontier_", "kaggle-frontier/frontier_"),
    ("GRPO v6 (ours)", "kaggle-grpo-v6-eval/sft_", "kaggle-real2-eval/sft_"),
]
# v7 (cluster runs, same scorer); the last row (SFT v7) is the one compared
MODELS_V7 = MODELS[:3] + [
    ("GRPO v6", "kaggle-grpo-v6-eval/sft_", "kaggle-real2-eval/sft_"),
    ("GRPO v7a", "cluster-grpo-v7-eval/sft_", "cluster-grpo-v7-eval/sft_"),
    ("GRPO v7b", "cluster-grpo-v7b-eval/sft_", "cluster-grpo-v7b-eval/sft_"),
    ("SFT v7 (ours)", "cluster-sft-v7-eval/sft_", "cluster-sft-v7-eval/sft_"),
]
TYPES = {"COSTS_MISSING": None, "SAME_BAR_FILL": "same_bar_fill",
         "LOOKAHEAD_SHIFT": "lookahead_shift", "FWD_LABEL_OVERLAP": "fwd_label_overlap",
         "SHUFFLED_CV": "shuffled_cv", "FULL_SAMPLE_FIT": "full_sample_fit",
         "IN_SAMPLE_REPORT": "in_sample_report", "HINDSIGHT_UNIVERSE": "hindsight_universe",
         "PUBLICATION_LAG": "publication_lag"}  # fmt: skip
BOOT = 2000


def _safe(rel: str) -> str:
    return "/".join(re.sub(r"[^A-Za-z0-9._-]", "_", p) for p in rel.split("/"))


def gold(lab: dict) -> dict[str, bool | None]:
    out = {}
    pnl = lab["simulates_pnl"] == "True"
    for t, col in TYPES.items():
        if col is None:  # costs: only notebooks that simulate P&L
            v = lab["ref_costs_missing"]
            out[t] = (v == "True") if pnl and v in ("True", "False") else (False if not pnl else None)
        else:
            v = lab[f"label_{col}"]
            out[t] = {"yes": True, "no": False, "n.a.": False}.get(v)  # unclear -> None
    return out


def read_runs(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    recs = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            recs[str(r["id"]).replace("\\", "/")] = r
    return recs


def predictions(labels: list[dict], recs: dict[str, dict]) -> list[dict | None]:
    out = []
    for lab in labels:
        key = _safe(lab["path"])
        rec = next((r for p, r in recs.items() if p.endswith(key)), None)
        if rec is None:
            out.append(None)  # not run
            continue
        ans = rec.get("answer") or {}
        types = {f.get("flaw_type") for f in ans.get("findings") or [] if isinstance(f, dict)}
        out.append({"answered": bool(ans.get("verdict")), "types": types})
    return out


def scores(golds: list[dict], preds: list[dict], idx: list[int]) -> dict:
    res, tp_all, fp_all, fn_all = {}, 0, 0, 0
    for t in TYPES:
        tp = fp = fn = 0
        for i in idx:
            g = golds[i][t]
            if g is None:
                continue
            p = t in preds[i]["types"]
            tp += g and p
            fp += (not g) and p
            fn += g and not p
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        res[t] = {"tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1}
        tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
    res["micro_f1"] = 2 * tp_all / (2 * tp_all + fp_all + fn_all) if tp_all + fp_all + fn_all else None
    res["micro_precision"] = tp_all / (tp_all + fp_all) if tp_all + fp_all else None
    res["micro_recall"] = tp_all / (tp_all + fn_all) if tp_all + fn_all else None
    agree = [(any(v for v in golds[i].values() if v)) == bool(preds[i]["types"]) for i in idx]
    res["any_flaw_agreement"] = sum(agree) / len(agree) if agree else None
    return res


def boot(golds, preds, idx, key, seed=0):
    rng = random.Random(seed)
    vals = []
    for _ in range(BOOT):
        s = scores(golds, preds, rng.choices(idx, k=len(idx)))[key]
        if s is not None:
            vals.append(s)
    vals.sort()
    return (vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]) if vals else (None, None)


def paired(golds, pa, pb, idx, key, seed=0):
    rng = random.Random(seed)
    d = []
    for _ in range(BOOT):
        pick = rng.choices(idx, k=len(idx))
        a, b = scores(golds, pa, pick)[key], scores(golds, pb, pick)[key]
        if a is not None and b is not None:
            d.append(b - a)
    d.sort()
    full = scores(golds, pb, idx)[key] - scores(golds, pa, idx)[key]
    return full, d[int(0.025 * len(d))], d[int(0.975 * len(d)) - 1], sum(x > 0 for x in d) / len(d)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--set", choices=("v2", "v7"), default="v2")
    args = ap.parse_args()
    args.out = args.out or f"report/tables/real_{args.set}"
    model_list = MODELS_V7 if args.set == "v7" else MODELS
    labels, sets = [], []
    for name, f in (("recheck", "audited29_recheck.csv"), ("new", "audited_v2.csv")):
        with (ROOT / "data" / "real" / f).open(encoding="utf-8") as fh:
            rows = list(csv.DictReader(fh))
        labels += rows
        sets += [name] * len(rows)
    trades = [lab.get("simulates_pnl") == "True" for lab in labels]
    golds = [gold(lab) for lab in labels]
    models = []
    for label, pre29, pre92 in model_list:
        p29 = predictions([lab for lab, s in zip(labels, sets) if s == "recheck"],
                          read_runs(RUNS / f"{pre29}audited_code_only.jsonl"))  # fmt: skip
        p92 = predictions([lab for lab, s in zip(labels, sets) if s == "new"],
                          read_runs(RUNS / f"{pre92}real2_code_only.jsonl"))  # fmt: skip
        it29, it92 = iter(p29), iter(p92)
        models.append((label, [next(it29) if s == "recheck" else next(it92) for s in sets]))
    pct = lambda v: "–" if v is None else f"{v:.0%}"  # noqa: E731
    out = ["# Real notebooks: per flaw type", "",
           "Labels: one labeller, every flaw type marked per notebook (`data/real/labelling_guide.md`); "
           "29 audited notebooks re-labelled + 92 new. Code only. Unclear labels are left out of that "
           "type; n.a. counts as not present. 95% bootstrap intervals over notebooks.", ""]  # fmt: skip
    summary = {}
    for subset, keep in (("all", ("recheck", "new")), ("trading", ("recheck", "new")),
                         ("new 92", ("new",)), ("audited 29", ("recheck",))):
        out += [f"## {subset}", "", "| model | notebooks run | answered | micro F1 [95% CI] | micro precision "
                "| micro recall | any-flaw agreement |", "|---" * 7 + "|"]  # fmt: skip
        ran = {}
        for label, preds in models:
            idx = [i for i, s in enumerate(sets) if s in keep and preds[i] is not None
                   and (subset != "trading" or trades[i])]
            ran[label] = idx
            if not idx:
                out.append(f"| {label} | 0 | – | – | – | – | – |")
                continue
            sc = scores(golds, preds, idx)
            lo, hi = boot(golds, preds, idx, "micro_f1")
            ci = f" [{pct(lo)}–{pct(hi)}]" if lo is not None else ""
            answered = sum(preds[i]["answered"] for i in idx)
            out.append(f"| {label} | {len(idx)} | {answered} | {pct(sc['micro_f1'])}{ci} | "
                       f"{pct(sc['micro_precision'])} | {pct(sc['micro_recall'])} | "
                       f"{pct(sc['any_flaw_agreement'])} |")  # fmt: skip
            summary[f"{subset}|{label}"] = {k: v for k, v in sc.items() if not isinstance(v, dict)}
        out += ["", f"F1 per type ({subset}; positives in brackets):", "",
                "| model | " + " | ".join(t.replace("_", " ").lower() for t in TYPES) + " |",
                "|---" * (len(TYPES) + 1) + "|"]  # fmt: skip
        for label, preds in models:
            idx = ran[label]
            if not idx:
                continue
            sc = scores(golds, preds, idx)
            out.append(f"| {label} | " + " | ".join(
                f"{pct(sc[t]['f1'])} (P {pct(sc[t]['precision'])}, R {pct(sc[t]['recall'])}; "
                f"{sc[t]['tp'] + sc[t]['fn']})" for t in TYPES) + " |")  # fmt: skip
        last_label, last = models[-1]
        rows = []
        for label, preds in models[:-1]:
            idx = sorted(set(ran[label]) & set(ran[last_label]))
            if not idx:
                continue
            d = paired(golds, preds, last, idx, "micro_f1")
            rows.append(f"| {label} | {len(idx)} | {d[0] * 100:+.0f} pts [{d[1] * 100:+.0f}, "
                        f"{d[2] * 100:+.0f}] P(>0)={d[3]:.2f} |")  # fmt: skip
        if rows:
            out += ["", f"Paired difference in micro F1, {last_label} minus each model on the same "
                    "notebooks:", "", "| vs | notebooks | difference [95% CI] |", "|---|---|---|"] + rows  # fmt: skip
        out.append("")
    path = ROOT / args.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.with_suffix(".md").write_text("\n".join(out) + "\n", encoding="utf-8")
    path.with_suffix(".json").write_text(json.dumps(summary, indent=1) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
