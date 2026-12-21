"""Leakage and integrity checks on the final extractor files. Exit code 0 = all pass.

    python check_splits.py            # reads <split>_final.jsonl
    python check_splits.py --suffix _clean
"""
import argparse
import json
import re
import sys

from common import CUTOFF_FY, DATA

SPLITS = ["train", "val", "test_main", "test_known_company"]
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  [{detail}]" if detail else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_final")
    sfx = ap.parse_args().suffix
    data = {}
    for s in SPLITS:
        p = DATA / "extractor" / f"{s}{sfx}.jsonl"
        data[s] = [json.loads(l) for l in p.open(encoding="utf-8")] if p.exists() else []
    print({s: len(v) for s, v in data.items()}, "\n")
    co = {s: {e["meta"]["group"] for e in v} for s, v in data.items()}
    fy = {s: [e["meta"]["fy"] for e in v] for s, v in data.items()}

    check("train / val / test_main use disjoint companies",
          not (co["train"] & co["val"]) and not (co["train"] & co["test_main"]) and not (co["val"] & co["test_main"]),
          f"overlaps: {len(co['train'] & co['val'])}, {len(co['train'] & co['test_main'])}, {len(co['val'] & co['test_main'])}")
    check("test_known_company companies all come from train", co["test_known_company"] <= co["train"],
          f"{len(co['test_known_company'] - co['train'])} outside train")
    check(f"train and val are all fiscal year <= {CUTOFF_FY}", all(y <= CUTOFF_FY for s in ("train", "val") for y in fy[s]),
          f"max {max(fy['train'] + fy['val'], default=None)}")
    check(f"both test sets are all fiscal year > {CUTOFF_FY}", all(y > CUTOFF_FY for s in ("test_main", "test_known_company") for y in fy[s]),
          f"min {min(fy['test_main'] + fy['test_known_company'], default=None)}")
    ids = [e["id"] for v in data.values() for e in v]
    check("no duplicate example ids", len(ids) == len(set(ids)), f"{len(ids) - len(set(ids))} duplicates")
    acc = {}
    for s, v in data.items():
        for e in v:
            acc.setdefault(e["meta"]["filing"]["accession"], set()).add(s)
    check("no filing appears in more than one split", all(len(x) == 1 for x in acc.values()),
          f"{sum(len(x) > 1 for x in acc.values())} filings")

    bad_span = bad_num = n = 0
    for v in data.values():
        for e in v:
            for f in e["target"]["facts"]:
                n += 1
                if f["source_span"] not in e["prompt"]:
                    bad_span += 1
                digits = re.sub(r"[^0-9]", "", f"{abs(f['value'])}".split(".")[0] if isinstance(f["value"], int) else f"{abs(f['value'])}".replace(".", ""))
                if digits and digits not in re.sub(r"[^0-9]", "", f["source_span"]):
                    bad_num += 1
    check("every source_span is an exact substring of its prompt", bad_span == 0, f"{bad_span} of {n:,} facts")
    check("every value's digits appear in its source_span", bad_num == 0, f"{bad_num} of {n:,} facts")
    empty = sum(1 for v in data.values() for e in v if not e["target"]["facts"])
    check("no example with an empty target", empty == 0, f"{empty} empty")
    print("\n" + ("ALL CHECKS PASSED" if all(results) else "SOME CHECKS FAILED"))
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()