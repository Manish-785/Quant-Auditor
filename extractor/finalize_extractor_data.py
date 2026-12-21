"""Last step before training: turn <split>_clean.jsonl into <split>_final.jsonl and report real SFT sequence lengths.

  1. Fix mis-decoded characters (filings parsed as latin-1 leave U+0097 where an em dash belongs). Applied to the
     prompt AND to every source_span, so spans stay exact substrings of the prompt.
  2. DEFAULT: keep only facts for the most recent period shown in the chunk (3 columns -> 1). Cuts the target ~3x,
     and matches how the tool is used (value as first reported in THIS filing). Use --all-periods to keep every column.
     The instruction in the prompt is amended to say so.
  3. Print prompt+target token lengths (real Qwen3 tokenizer, compact JSON) before and after.

    python filter_mixed.py
    python finalize_extractor_data.py            # current period only
    python finalize_extractor_data.py --all-periods
"""
import argparse
import json

from common import DATA, make_token_counter
from filings import fix_c1

SPLITS = ["train", "val", "test_main", "test_known_company"]
NOTE = "Extract only the most recent period shown in the excerpt. "
ANCHOR = "Omit any concept that is not in the excerpt"   # also present in prompts with a fiscal-year line


def compact(target) -> str:
    return json.dumps(target, separators=(",", ":"), ensure_ascii=False)


def finalize(ex: dict, current_only: bool) -> dict:
    ex = json.loads(json.dumps(ex))                                    # deep copy
    ex["prompt"] = fix_c1(ex["prompt"])
    facts = ex["target"]["facts"]
    for f in facts:
        f["source_span"] = fix_c1(f["source_span"])
    if current_only and facts:
        latest = max(f["period_end"] for f in facts)
        ex["target"]["facts"] = [f for f in facts if f["period_end"] == latest]
        ex["prompt"] = ex["prompt"].replace(ANCHOR, NOTE + ANCHOR, 1)
    return ex


def lengths(exs, count):
    seq = sorted(count(e["prompt"]) + count(compact(e["target"])) for e in exs)
    q = lambda p: seq[min(len(seq) - 1, int(p * len(seq)))]
    over = sum(x > 4096 for x in seq)
    return f"p50 {q(.5)}  p90 {q(.9)}  p99 {q(.99)}  max {seq[-1]}  | over 4096: {over} ({over/len(seq):.1%})  over 2048: {sum(x > 2048 for x in seq)}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all-periods", action="store_true")
    a = ap.parse_args()
    count, name = make_token_counter()
    print("token counter:", name)
    out = DATA / "extractor"
    before, after = [], []
    for split in SPLITS:
        p = out / f"{split}_clean.jsonl"
        if not p.exists():
            print(f"missing {p.name}: run filter_mixed.py first")
            continue
        exs = [json.loads(l) for l in p.open(encoding="utf-8")]
        fin = [finalize(e, not a.all_periods) for e in exs]
        for e in fin:                                                   # spans must still be verbatim in the prompt
            assert all(f["source_span"] in e["prompt"] for f in e["target"]["facts"]), e["id"]
        (out / f"{split}_final.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in fin), encoding="utf-8")
        before += exs
        after += fin
        nf0, nf1 = sum(len(e["target"]["facts"]) for e in exs), sum(len(e["target"]["facts"]) for e in fin)
        print(f"{split:20s} {len(fin):5d} examples, facts {nf0} -> {nf1}")
    if before:
        print("\nSFT sequence = prompt + target (compact JSON):")
        print("  before:", lengths(before, count))
        print("  after :", lengths(after, count))


if __name__ == "__main__":
    main()