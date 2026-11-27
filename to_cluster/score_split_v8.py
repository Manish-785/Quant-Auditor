"""Score models on the fixed v8 split (bundle/repo/data/real/split_v8.json), same scoring as
scripts/real_table.py: micro F1 / precision / recall over flaw types, 95% bootstrap CI over
notebooks, paired difference (bootstrap) of each model against the first one.

    python score_split_v8.py --side test \
        --model "SFT v7=sft-v7-eval/sft_" --model "GRPO v7b=grpo-v7b-eval/sft_" [--out f.json]

A model is ``label=<prefix>``: its runs are ``<prefix>audited_code_only.jsonl`` (the 29) and
``<prefix>real2_code_only.jsonl`` (the 92), as eval_auditor.py / the Kaggle runs write them; or
``label=<prefix29>|<prefix92>`` when the two come from different folders (e.g. locally
``Untrained=runs/kaggle-grpo-v6-eval/|runs/kaggle-real2-eval/``).
Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--side", default="test", choices=("train", "val", "test", "all"))
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--repo", default=str(HERE / "bundle" / "repo"), help="has data/real and scripts/real_table.py")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    repo = Path(args.repo)
    spec = importlib.util.spec_from_file_location("real_table", repo / "scripts/real_table.py")
    rt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rt)
    split = json.loads((repo / "data/real/split_v8.json").read_text())
    side = {n["key"]: n["side"] for n in split["notebooks"]}
    labels = []
    for name, f in (("audited", "audited29_recheck.csv"), ("real2", "audited_v2.csv")):
        for lab in csv.DictReader((repo / "data/real" / f).open(encoding="utf-8")):
            lab["_key"], lab["_set"] = f"{name}:{lab['id']}", name
            labels.append(lab)
    golds = [rt.gold(lab) for lab in labels]
    keep = [i for i, lab in enumerate(labels) if args.side == "all" or side[lab["_key"]] == args.side]

    results, preds_all = {}, []
    for spec_m in args.model:
        label, prefix = spec_m.split("=", 1)
        p29, p92 = prefix.split("|") if "|" in prefix else (prefix, prefix)
        recs = {"audited": rt.read_runs(Path(p29 + "audited_code_only.jsonl")),
                "real2": rt.read_runs(Path(p92 + "real2_code_only.jsonl"))}
        preds = [rt.predictions([lab], recs[lab["_set"]])[0] for lab in labels]
        idx = [i for i in keep if preds[i] is not None]
        sc = rt.scores(golds, preds, idx)
        lo, hi = rt.boot(golds, preds, idx, "micro_f1")
        nontrade = [i for i in idx if labels[i]["simulates_pnl"] != "True"]
        flagged = sum(bool(preds[i]["types"]) for i in nontrade)
        results[label] = {"notebooks": len(idx), "missing": len(keep) - len(idx),
                          "micro_f1": sc["micro_f1"], "micro_f1_ci": [lo, hi],
                          "precision": sc["micro_precision"], "recall": sc["micro_recall"],
                          "nontrading_any_type_named": f"{flagged}/{len(nontrade)}",
                          "per_type_f1": {t: sc[t]["f1"] for t in rt.TYPES}}  # fmt: skip
        preds_all.append((label, preds))
    base_label, base = preds_all[0]
    for label, preds in preds_all[1:]:
        idx = [i for i in keep if preds[i] is not None and base[i] is not None]
        d, lo, hi, p_better = rt.paired(golds, base, preds, idx, "micro_f1")  # model - base
        results[label][f"micro_f1_minus_{base_label}"] = {"diff": d, "ci": [lo, hi], "share_of_resamples_better": p_better, "notebooks": len(idx)}

    pct = lambda v: "n/a" if v is None else f"{100 * v:.0f}%"  # noqa: E731
    print(f"v8 split, side={args.side}: {len(keep)} notebooks")
    print(f"| model | n | micro F1 [95% CI] | precision | recall | non-trading named a type | vs {base_label} |")
    print("|---|---|---|---|---|---|---|")
    for label, r in results.items():
        d = r.get(f"micro_f1_minus_{base_label}")
        ds = f"{100 * d['diff']:+.0f} [{100 * d['ci'][0]:+.0f}, {100 * d['ci'][1]:+.0f}]" if d else ""
        print(f"| {label} | {r['notebooks']} | {pct(r['micro_f1'])} [{pct(r['micro_f1_ci'][0])}–{pct(r['micro_f1_ci'][1])}] "
              f"| {pct(r['precision'])} | {pct(r['recall'])} | {r['nontrading_any_type_named']} | {ds} |")
    if args.out:
        Path(args.out).write_text(json.dumps({"side": args.side, "notebooks": len(keep), "models": results}, indent=1) + "\n")


if __name__ == "__main__":
    main()
