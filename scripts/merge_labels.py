"""Merge the labellers' sheets of the real-notebook pack (``scripts/build_labelling_pack.py``).

    python scripts/merge_labels.py [--pack data/real/labelling]

Reads every ``labels_<name>.xlsx`` in the pack and:

1. checks the values (allowed values, ``evidence`` for every ``yes``, nothing left empty);
2. reports agreement on the notebooks everyone labelled (``double_label`` = yes): per column,
   the share of identical answers and Cohen's kappa, **before** disagreements are settled
   (the number the paper reports), into ``agreement.json``;
3. writes ``disagreements.csv`` (notebook, column, each labeller's answer, an empty ``agreed``
   and ``reason``). Once the labellers fill ``agreed`` together, running the script again
   uses those values;
4. writes the merged labels in the format of ``data/real/audited30.csv`` (so
   ``scripts/score_real_audit.py`` scores them) plus one ``label_<column>`` column per flaw type (the answers as given)
   and ``checked_all_types`` = True: ``data/real/audited_v2.csv`` (the new notebooks) and
   ``data/real/audited29_recheck.csv`` (the 29 labelled again), and ``recheck_vs_first.json``,
   how the recheck compares with the first audit's three columns.

Mapping to the first audit's columns: ``ref_costs_missing`` from ``costs`` (missing = True,
present = False, n.a. = empty); ``ref_same_bar_fill`` from ``same_bar_fill`` (unclear =
empty, n.a. = False); ``ref_leakage`` = yes if any of look-ahead, forward-label overlap,
shuffled CV, full-sample fit is yes, else unclear if any is unclear, else no; ``note_types``
lists every flaw type marked yes.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_labelling_pack import COLUMNS  # noqa: E402

TYPE_COLUMNS = {
    "same_bar_fill": "SAME_BAR_FILL", "lookahead_shift": "LOOKAHEAD_SHIFT",
    "fwd_label_overlap": "FWD_LABEL_OVERLAP", "shuffled_cv": "SHUFFLED_CV",
    "full_sample_fit": "FULL_SAMPLE_FIT", "in_sample_report": "IN_SAMPLE_REPORT",
    "hindsight_universe": "HINDSIGHT_UNIVERSE", "publication_lag": "PUBLICATION_LAG",
}  # fmt: skip
LEAKAGE = ("lookahead_shift", "fwd_label_overlap", "shuffled_cv", "full_sample_fit")
LABEL_COLUMNS = ["simulates_pnl", "costs", *TYPE_COLUMNS]
ALLOWED = {name: allowed for name, allowed, _ in COLUMNS if allowed}
# "n.a." (the flaw cannot apply, e.g. no trading) is accepted in every flaw column and scored
# as not present
for _col in TYPE_COLUMNS:
    if "n.a." not in ALLOWED[_col]:
        ALLOWED[_col] = ALLOWED[_col] + ["n.a."]


def read_sheet(path: Path) -> list[dict]:
    from openpyxl import load_workbook

    ws = load_workbook(path, read_only=True, data_only=True)["labels"]
    rows = list(ws.iter_rows(values_only=True))
    head = [str(h) for h in rows[0]]
    out = []
    for vals in rows[1:]:
        if not any(v not in (None, "") for v in vals):
            continue
        r = {h: ("" if v is None else str(v).strip()) for h, v in zip(head, vals)}
        r["id"] = str(int(float(r["id"])))
        out.append(r)
    return out


def check(rows: list[dict], who: str, warnings: list[str] | None = None) -> list[str]:
    """Errors (values the merge cannot use); a 'yes' without evidence is only a warning."""
    errors = []
    warnings = [] if warnings is None else warnings
    for r in rows:
        if not any(r.get(c) for c in LABEL_COLUMNS):
            continue  # not started: counted as not labelled, not as an error
        for col in LABEL_COLUMNS:
            v = r.get(col, "")
            if v == "":
                errors.append(f"{who} {r['id']}: {col} is empty")
            elif v not in ALLOWED[col]:
                errors.append(f"{who} {r['id']}: {col} = {v!r}, not one of {ALLOWED[col]}")
        if any(r.get(c) == "yes" for c in TYPE_COLUMNS) and not r.get("evidence"):
            warnings.append(f"{who} {r['id']}: a 'yes' without evidence")
    return errors


def kappa(a: list[str], b: list[str]) -> float | None:
    """Cohen's kappa of two labellers' answers (None when chance agreement is total)."""
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / (n * n)
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def to_reference(r: dict) -> dict:
    yes = [t for c, t in TYPE_COLUMNS.items() if r[c] == "yes"]
    leak = ("yes" if any(r[c] == "yes" for c in LEAKAGE)
            else "unclear" if any(r[c] == "unclear" for c in LEAKAGE) else "no")  # fmt: skip
    out = {
        "id": r["id"], "repo": r["repo"], "notebook": r["notebook"], "path": r["path"],
        "simulates_pnl": str(r["simulates_pnl"] == "yes"),
        "ref_costs_missing": {"missing": "True", "present": "False"}.get(r["costs"], ""),
        "ref_same_bar_fill": {"yes": "True", "no": "False", "n.a.": "False"}.get(r["same_bar_fill"], ""),
        "ref_leakage": leak, "note_types": ";".join(yes), "in_eval": "True",
    }  # fmt: skip
    out.update({f"label_{c}": r[c] for c in TYPE_COLUMNS})  # the answers as given
    out["checked_all_types"] = "True"
    out["labelled_by"] = r.get("labeller", "")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="data/real/labelling")
    ap.add_argument("--out", default="data/real", help="where the merged label files go")
    args = ap.parse_args()
    pack, out_dir = ROOT / args.pack, ROOT / args.out
    with (pack / "assignment.csv").open(encoding="utf-8") as fh:
        assignment = {r["id"]: r for r in csv.DictReader(fh)}
    sheets = {p.stem.removeprefix("labels_"): read_sheet(p) for p in sorted(pack.glob("labels_*.xlsx"))}
    warnings: list[str] = []
    errors = [e for who, rows in sheets.items() for e in check(rows, who, warnings)]
    by_id: dict[str, dict[str, dict]] = {}
    for who, rows in sheets.items():
        for r in rows:
            by_id.setdefault(r["id"], {})[who] = r
    labellers = sorted(sheets)
    double = sorted((i for i, a in assignment.items() if a["double_label"] == "yes"), key=int)

    # agreement before settling (only notebooks everyone has filled in)
    complete = [i for i in double if all(w in by_id.get(i, {}) for w in labellers)
                and all(by_id[i][w].get(c) for w in labellers for c in LABEL_COLUMNS)]  # fmt: skip
    agreement = {"notebooks": len(complete), "of": len(double), "labellers": labellers, "columns": {}}
    if len(labellers) == 2 and complete:
        a, b = labellers
        for col in LABEL_COLUMNS:
            xa = [by_id[i][a][col] for i in complete]
            xb = [by_id[i][b][col] for i in complete]
            agreement["columns"][col] = {"agree": round(sum(x == y for x, y in zip(xa, xb)) / len(xa), 3),
                                         "kappa": kappa(xa, xb)}  # fmt: skip
    (pack / "agreement.json").write_text(json.dumps(agreement, indent=1) + "\n")

    # disagreements, keeping what the labellers already agreed
    dis_path = pack / "disagreements.csv"
    agreed = {}
    if dis_path.exists():
        with dis_path.open(encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                if r.get("agreed"):
                    agreed[(r["id"], r["column"])] = r["agreed"]
    dis_rows = []
    for i in complete:
        for col in LABEL_COLUMNS:
            answers = {w: by_id[i][w][col] for w in labellers}
            if len(set(answers.values())) > 1:
                dis_rows.append({"id": i, "notebook": assignment[i]["notebook"], "column": col,
                                 **answers, "agreed": agreed.get((i, col), ""),
                                 "reason": ""})  # fmt: skip
    with dis_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "notebook", "column", *labellers, "agreed", "reason"])
        w.writeheader()
        w.writerows(dis_rows)
    unsettled = [d for d in dis_rows if not d["agreed"]]

    # one label set per notebook: the labeller's, or the settled one for double-labelled
    merged = {"new": [], "recheck": []}
    for i, a in sorted(assignment.items(), key=lambda kv: int(kv[0])):
        got = by_id.get(i, {})
        if not got:
            continue
        r = dict(next(iter(got.values())), **{k: a[k] for k in ("repo", "notebook", "path")})
        if a["double_label"] == "yes":
            if i not in complete:
                # one labeller only (the second sheet not filled in): that labeller's labels,
                # and the notebook does not count in the agreement
                done = [w for w in labellers if w in got and all(got[w].get(c) for c in LABEL_COLUMNS)]
                if len(done) != 1:
                    continue
                merged[a["set"]].append(to_reference(dict(got[done[0]], **{k: a[k] for k in (
                    "repo", "notebook", "path")})))  # fmt: skip
                continue
            for col in LABEL_COLUMNS:
                vals = {got[w][col] for w in labellers}
                r[col] = vals.pop() if len(vals) == 1 else agreed.get((i, col), "")
            if any(r[c] == "" for c in LABEL_COLUMNS):
                continue  # a disagreement not settled yet
            r["labeller"] = "+".join(labellers)
        elif any(not r.get(c) for c in LABEL_COLUMNS):
            continue  # not labelled yet
        merged[a["set"]].append(to_reference(r))
    fields = list(to_reference({**{c: "no" for c in LABEL_COLUMNS}, "id": "0", "repo": "",
                                "notebook": "", "path": "", "costs": "missing"}))  # fmt: skip
    for kind, name in (("new", "audited_v2.csv"), ("recheck", "audited29_recheck.csv")):
        with (out_dir / name).open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(merged[kind])

    # recheck against the first audit's three columns
    with (ROOT / "data" / "real" / "audited30.csv").open(encoding="utf-8") as fh:
        first = {r["id"]: r for r in csv.DictReader(fh)}
    cmp = {}
    for col in ("ref_costs_missing", "ref_same_bar_fill", "ref_leakage"):
        pairs = [(first[r["id"]][col], r[col]) for r in merged["recheck"] if r["id"] in first]
        pairs = [(x, y) for x, y in pairs if x != "" and y != ""]
        cmp[col] = {"notebooks": len(pairs), "same": sum(x == y for x, y in pairs),
                    "changed": [f"{x}->{y}" for x, y in pairs if x != y]}  # fmt: skip
    (pack / "recheck_vs_first.json").write_text(json.dumps(cmp, indent=1) + "\n")

    print(json.dumps({"sheets": {w: len(r) for w, r in sheets.items()}, "errors": len(errors),
                      "warnings": len(warnings),
                      "double_labelled_complete": f"{len(complete)}/{len(double)}",
                      "disagreements": len(dis_rows), "unsettled": len(unsettled),
                      "audited_v2": len(merged["new"]), "recheck": len(merged["recheck"])},
                     indent=1))  # fmt: skip
    for e in errors[:30]:
        print("  ", e)
    if agreement["columns"]:
        print("agreement before settling:", json.dumps(agreement["columns"]))


if __name__ == "__main__":
    main()
