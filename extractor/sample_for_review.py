"""Make a readable review pack: ~50 examples to check by hand against the real filings.

    python sample_for_review.py            # writes data/extractor/review_pack.md  (seeded, stratified by split and kind)
Reviewer: open each filing link, find the table, confirm the numbers / scale / period in the target.
"""
import argparse
import json
import random

import pandas as pd
from common import DATA

SPLITS = {"train": 18, "val": 10, "test_main": 11, "test_known_company": 11}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="_final")
    sfx = ap.parse_args().suffix
    cos = pd.read_csv(DATA / "extractor" / "companies.csv", dtype={"cik": str}).set_index("cik")
    rng = random.Random(3407)
    lines = ["# Extractor review pack", "",
             "For each item: open the filing, find the statement, and tick the boxes. Report anything that is wrong.", ""]
    n = 0
    for split, k in SPLITS.items():
        p = DATA / "extractor" / f"{split}{sfx}.jsonl"
        if not p.exists():
            continue
        exs = [json.loads(l) for l in p.open(encoding="utf-8")]
        for e in rng.sample(exs, min(k, len(exs))):
            n += 1
            cik, acc, kind = e["meta"]["group"], e["meta"]["filing"]["accession"], e["meta"]["kind"]
            tk = cos.loc[cik, "ticker"] if cik in cos.index else cik
            url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc.replace('-', '')}/"
            lines += [f"## {n}. {tk} · {kind} · FY{e['meta']['fy']} · {split}", f"Filing: {url}  (accession {acc}, filed {e['meta']['filing']['filed_date']})", "",
                      "```", e["prompt"].split("Excerpt:\n", 1)[1][:1500], "```", "", "| concept | value | scale | unit | period_end | source_span |", "|---|---|---|---|---|---|"]
            for f in e["target"]["facts"]:
                lines.append(f"| {f['concept']} | {f['value']} | {f['scale']} | {f['unit']} | {f['period_end']} | {f['source_span']} |")
            lines += ["", "- [ ] values match the filing  - [ ] scale correct  - [ ] period correct  - [ ] nothing visible was missed", ""]
    out = DATA / "extractor" / "review_pack.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {n} items to {out}")


if __name__ == "__main__":
    main()