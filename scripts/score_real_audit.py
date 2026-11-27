"""Score the auditor on the 30 hand-audited notebooks (the design notes 2, the real-world test).

    python scripts/score_real_audit.py --run runs/kaggle-sft-v3/sft_audited_code_only.jsonl \
        [--labels data/real/audited30.csv] [--out report/tables/real_audit]

``--run`` is ``scripts/run_agent.py`` output on the notebooks listed by the bundle's
``audited.txt`` (record ids are the notebook paths, as given to ``--notebook-list``). Each
record is matched to its label row by the label's repository path (as written into the
bundle, with ``build_dataset.safe_path``).

The hand audit labelled three things per notebook (``data/backtest_notebook_audit.csv``),
and these are the **strict reference**:

* costs: missing (``ref_costs_missing``; only for notebooks that simulate profits);
* fills at the signal bar's close (``ref_same_bar_fill``);
* look-ahead or leakage (``ref_leakage``: yes / no / unclear; unclear rows are left out of
  that category).

The auditor's flaw types map onto them: COSTS_MISSING -> costs, SAME_BAR_FILL -> fills,
any of LOOKAHEAD_SHIFT / FWD_LABEL_OVERLAP / SHUFFLED_CV / FULL_SAMPLE_FIT -> leakage. A
notebook is flawed in the strict reference if any of the three is. Flaw types read from the
audit's notes (``note_types``: parameter searches reported in sample, hindsight universes,
full-sample fits; to be confirmed) are scored separately, as recall only, because the audit
did not check every notebook for them. Findings outside both are listed as "other" and
not counted as false alarms: the audit did not look for them.

Writes ``<out>.md`` (one row per notebook) and ``<out>.json`` (the summary), and prints it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LEAKAGE = {"LOOKAHEAD_SHIFT", "FWD_LABEL_OVERLAP", "SHUFFLED_CV", "FULL_SAMPLE_FIT"}


def _safe(rel: str) -> str:
    import re

    return "/".join(re.sub(r"[^A-Za-z0-9._-]", "_", part) for part in rel.split("/"))


def _truthy(v) -> bool | None:
    if v is None or (isinstance(v, float) and v != v) or v == "":
        return None
    return str(v).strip().lower() in ("true", "1", "yes")


def _rate(hits: int, n: int) -> float | None:
    return round(hits / n, 3) if n else None


def score(records: list[dict], labels: list[dict]) -> tuple[list[dict], dict]:
    by_path = {}
    for r in records:
        by_path[str(r["id"]).replace("\\", "/")] = r
    rows = []
    for lab in labels:
        if not _truthy(lab.get("in_eval")):
            continue
        key = _safe(lab["path"])
        rec = next((r for p, r in by_path.items() if p.endswith(key)), None)
        ans = (rec or {}).get("answer") or {}
        types = {f.get("flaw_type") for f in ans.get("findings") or [] if isinstance(f, dict)}
        sim = _truthy(lab.get("simulates_pnl"))
        ref = {"costs": _truthy(lab.get("ref_costs_missing")) if sim else None,
               "fill": _truthy(lab.get("ref_same_bar_fill")),
               "leakage": {"yes": True, "no": False}.get(str(lab.get("ref_leakage")))}  # fmt: skip
        pred = {"costs": "COSTS_MISSING" in types, "fill": "SAME_BAR_FILL" in types,
                "leakage": bool(types & LEAKAGE)}  # fmt: skip
        notes = {t for t in str(lab.get("note_types") or "").split(";") if t}
        rows.append({
            "id": int(lab["id"]), "notebook": lab["notebook"], "found": rec is not None,
            "answered": bool(ans.get("verdict")), "verdict": ans.get("verdict"),
            "ref_flawed": any(v for v in ref.values() if v),
            "ref": ref, "pred": pred, "types": sorted(t for t in types if t),
            "note_types": sorted(notes), "note_found": sorted(notes & types),
            "other": sorted(types - LEAKAGE - {"COSTS_MISSING", "SAME_BAR_FILL"} - notes),
        })  # fmt: skip
    summary: dict = {"notebooks": len(rows), "found": sum(r["found"] for r in rows),
                     "answered": sum(r["answered"] for r in rows)}  # fmt: skip
    ans = [r for r in rows if r["answered"]]
    summary["verdict_agreement"] = _rate(
        sum((r["verdict"] == "flawed") == r["ref_flawed"] for r in ans), len(ans)
    )
    summary["flagged"] = sum(r["verdict"] == "flawed" for r in ans)
    summary["ref_flawed"] = sum(r["ref_flawed"] for r in rows)
    for cat in ("costs", "fill", "leakage"):
        scored = [r for r in ans if r["ref"][cat] is not None]
        pos = [r for r in scored if r["ref"][cat]]
        neg = [r for r in scored if not r["ref"][cat]]
        tp = sum(r["pred"][cat] for r in pos)
        fp = sum(r["pred"][cat] for r in neg)
        summary[cat] = {"scored": len(scored), "positives": len(pos), "recall": _rate(tp, len(pos)),
                        "false_positive_rate": _rate(fp, len(neg)),
                        "precision": _rate(tp, tp + fp)}  # fmt: skip
    noted = [r for r in ans if r["note_types"]]
    summary["note_types_recall"] = _rate(sum(len(r["note_found"]) for r in noted),
                                         sum(len(r["note_types"]) for r in noted))  # fmt: skip
    summary["other_findings"] = sum(len(r["other"]) for r in ans)
    return rows, summary


def markdown(rows: list[dict], summary: dict) -> str:
    def cell(r, cat):
        ref, pred = r["ref"][cat], r["pred"][cat]
        if ref is None:
            return "-" if not pred else "(found)"
        return {(True, True): "yes ✓", (True, False): "yes ✗ missed", (False, True): "no ✗ flagged",
                (False, False): "no ✓"}[(ref, pred)]  # fmt: skip

    lines = ["# Auditor on the 30 hand-audited notebooks", "",
             f"Summary: `{json.dumps(summary)}`", "",
             "| # | notebook | verdict | costs missing | same-bar fill | leakage | from notes "
             "| other |", "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in rows:
        v = r["verdict"] or "no answer"
        mark = "✓" if r["answered"] and (r["verdict"] == "flawed") == r["ref_flawed"] else "✗"
        notes = ", ".join(f"{t}{' ✓' if t in r['note_found'] else ' ✗'}" for t in r["note_types"])
        other = ", ".join(r["other"])
        lines.append(f"| {r['id']} | {r['notebook']} | {v} {mark} | {cell(r, 'costs')} | "
                     f"{cell(r, 'fill')} | {cell(r, 'leakage')} | {notes} | {other} |")  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> None:
    import csv

    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--labels", default="data/real/audited30.csv")
    ap.add_argument("--out", default="report/tables/real_audit")
    args = ap.parse_args()
    run = Path(args.run)
    records = [json.loads(ln) for ln in run.read_text(encoding="utf-8").splitlines() if ln.strip()]
    with (ROOT / args.labels).open(encoding="utf-8") as fh:
        labels = list(csv.DictReader(fh))
    rows, summary = score(records, labels)
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".md").write_text(markdown(rows, summary), encoding="utf-8")
    out.with_suffix(".json").write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
