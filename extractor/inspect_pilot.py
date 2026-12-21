"""Read the built jsonl files and show what the labeller did and did not catch (no network needed).

    python inspect_pilot.py            # uses QA_DATA / data/extractor/*.jsonl
"""
import argparse
import json
import re
from collections import Counter, defaultdict

from common import DATA, make_token_counter
from filings import parse_number
from labels import HINTS

EXAMPLES = ["train", "val", "test_main", "test_known_company"]
KINDS = ["income", "balance", "cashflow"]


SUFFIX = ""


def load():
    for split in EXAMPLES:
        p = DATA / "extractor" / f"{split}{SUFFIX}.jsonl"
        if p.exists():
            for line in p.open():
                yield json.loads(line)


def main():
    global SUFFIX
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")      # Windows consoles choke on filing characters
    ap = argparse.ArgumentParser()
    ap.add_argument("--suffix", default="", help="e.g. _clean to read train_clean.jsonl etc.")
    SUFFIX = ap.parse_args().suffix
    exs = list(load())
    print(f"{len(exs)} examples:", dict(Counter(e["meta"]["split"] for e in exs)))
    by_kind = defaultdict(list)
    for e in exs:
        by_kind[e["meta"]["kind"]].append(e)

    print("\n== facts per example, tokens per example ==")
    for k in KINDS:
        L = by_kind[k]
        if L:
            n = [len(e["target"]["facts"]) for e in L]
            t = sorted(e["meta"]["tokens"] for e in L)
            print(f"{k:9s} n={len(L):4d}  facts avg {sum(n)/len(n):4.1f} (min {min(n)})  tokens median {t[len(t)//2]} max {t[-1]}")

    count, name = make_token_counter()
    seq = sorted(count(e["prompt"]) + count(json.dumps({"facts": e["target"]["facts"]})) for e in exs)
    tgt = sorted(count(json.dumps({"facts": e["target"]["facts"]})) for e in exs)
    q = lambda L, p: L[min(len(L) - 1, int(p * len(L)))]
    print(f"\n== FULL SFT SEQUENCE = prompt + target JSON, tokens ({name}) ==")
    print(f"prompt+target  p50 {q(seq,.5)}  p90 {q(seq,.9)}  p99 {q(seq,.99)}  max {seq[-1]}   | target alone p50 {q(tgt,.5)} p90 {q(tgt,.9)}")
    print(f"examples over 4096: {sum(x > 4096 for x in seq)} ({sum(x > 4096 for x in seq)/len(seq):.1%})   over 6144: {sum(x > 6144 for x in seq)}")

    print("\n== % of chunks of each kind with >=1 label for the concept (low = absent from filings OR missed) ==")
    for k in KINDS:
        L = by_kind[k]
        if not L:
            continue
        cnt = Counter(c for e in L for c in {f["concept"] for f in e["target"]["facts"]})
        row = {c: round(100 * v / len(L)) for c, v in cnt.items()}
        print(f"{k}: " + ", ".join(f"{c} {p}%" for c, p in sorted(row.items(), key=lambda x: -x[1])))

    print("\n== rows that look like a concept (label hint) and contain numbers, but were NOT labelled: top 25 ==")
    miss = Counter()
    for e in exs:
        body = e["prompt"].split("Excerpt:\n", 1)[1].splitlines()
        spans = {f["source_span"] for f in e["target"]["facts"]}
        for row in body:
            cells = row.split(" | ")
            if row in spans or len(cells) < 2 or parse_number(cells[0])[0] is not None:
                continue
            if not any(parse_number(c)[0] is not None for c in cells[1:]):
                continue
            hit = [c for c, rx in HINTS.items() if rx.search(cells[0])]
            if hit:
                miss[(e["meta"]["kind"], cells[0][:60].lower(), hit[0])] += 1
    for (k, label, c), n in miss.most_common(25):
        print(f"{n:4d}  {k:8s} '{label}'  (looks like {c})")

    print("\n== chunks with no scale line (whole-dollar filers are fine: scale must be 1) ==")
    ns = [e for e in exs if not re.search(r"\bin (thousands|millions|billions)\b", e["prompt"].split("Excerpt:\n", 1)[1][:400], re.I)]
    sc = Counter(f["scale"] for e in ns for f in e["target"]["facts"])
    print(f"{len(ns)} labelled chunks without a visible scale line; scales used in their labels: {dict(sc)}")
    print("   -> any scale other than 1 here means the scale was inferred from XBRL, not shown in the text (needs a look)")

    print("\n== two random examples to read ==")
    import random
    random.seed(1)
    for e in random.sample(exs, min(2, len(exs))):
        print("-" * 70, e["meta"]["kind"], e["meta"]["fy"], e["meta"]["tokens"], "tokens")
        print(e["prompt"].split("Excerpt:\n", 1)[1][:900])
        print("TARGET:", json.dumps(e["target"]["facts"][:3])[:600])


if __name__ == "__main__":
    main()