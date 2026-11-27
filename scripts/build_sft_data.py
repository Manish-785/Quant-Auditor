"""Build the auditor SFT dataset from generated pairs (the design notes sections 5.1, 6, 8).

    python scripts/build_sft_data.py --items data/auditor/gen-v2/items.jsonl.gz \
        --out data/auditor/sft-v2          (``--items`` may also be a .jsonl.gz)

Steps (auditor.sft):
1. split every pair by template (:mod:`auditor.sft.splits`): one test template per family,
   ~11% of the train templates' pairs as validation;
2. drop validation pairs whose code also occurs in train (repeated parameter draws);
3. balance the test set: at most ``--test-pairs`` single-flaw pairs per flaw type (chosen by
   a hash of the pair id, so the choice is stable), plus all two-flaw pairs;
4. build prompt and target per item (:mod:`auditor.sft.format`) and check that no prompt
   contains a label (flaw type names, ids, generation settings);
5. score the model-free baselines on val and test (:mod:`auditor.sft.baselines`).

Writes ``train.jsonl``, ``val.jsonl``, ``test.jsonl`` (one example per line: id, task,
prompt, target, meta), ``system_prompt.txt``, ``card.json`` and ``baselines.json``. Upload
the folder as the Kaggle Dataset ``qa-auditor-sft-data``. The training notebook builds chat
messages with ``auditor.sft.messages(example)``; ``meta`` is for scoring only and must
never be shown to the model.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
import sys
import zlib
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.contracts import FLAW_TYPES  # noqa: E402
from auditor.sft import PLAN_VERSION, PROMPT_VERSION, SYSTEM_PROMPT, example, split_of  # noqa: E402
from auditor.sft.baselines import BASELINES  # noqa: E402
from auditor.sft.score import aggregate, score  # noqa: E402
from auditor.sft.splits import TEST_TEMPLATES  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN_KEYS = ("injected", "variant", "NO_COST_FORM", "LOOKAHEAD_FORM", "COST_STYLE")


def leaks(prompt: str, item: dict) -> list[str]:
    """Label information that must never appear in a prompt."""
    found = [f for f in FLAW_TYPES if f in prompt]
    found += [k for k in FORBIDDEN_KEYS if k in prompt]
    seed = str(item["seed"])  # generator seeds are 9-10 digits; short ones match by chance
    found += [s for s in (item["pair_id"], seed) if s in prompt and (s != seed or len(s) >= 6)]
    return found


def _hash(s: str) -> int:
    return zlib.crc32(s.encode())


def build(items: list[dict], test_pairs: int) -> tuple[dict[str, list[dict]], dict]:
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        by_pair[it["pair_id"]].append(it)
    split_pairs: dict[str, list[str]] = defaultdict(list)
    for pid, its in by_pair.items():
        splits = {split_of(it) for it in its}
        if len(its) != 2 or len(splits) != 1:
            raise ValueError(f"{pid}: {len(its)} items in splits {splits}")
        split_pairs[splits.pop()].append(pid)

    train_code = {it["code"] for pid in split_pairs["train"] for it in by_pair[pid]}
    kept_val = [
        p for p in split_pairs["val"] if not any(it["code"] in train_code for it in by_pair[p])
    ]
    dropped_val = len(split_pairs["val"]) - len(kept_val)
    split_pairs["val"] = kept_val

    per_type: dict[str, list[str]] = defaultdict(list)
    combos = []
    for pid in split_pairs["test"]:
        injected = by_pair[pid][0]["injected"]
        (per_type[injected[0]] if len(injected) == 1 else combos).append(pid)
    test = list(combos)
    for _, pids in sorted(per_type.items()):
        test += sorted(pids, key=_hash)[:test_pairs]
    split_pairs["test"] = test

    out: dict[str, list[dict]] = {}
    problems = []
    for split in ("train", "val", "test"):
        examples = []
        for pid in sorted(split_pairs[split]):
            for it in sorted(by_pair[pid], key=lambda i: i["role"]):
                ex = example(it, split)
                bad = leaks(ex["prompt"], it)
                if bad:
                    problems.append(f"{it['id']}: prompt contains {bad}")
                examples.append(ex)
        out[split] = examples
    if problems:
        raise ValueError("label leaks in prompts:\n" + "\n".join(problems[:20]))
    return out, {"val_pairs_dropped_repeated_code": dropped_val}


def card(data: dict[str, list[dict]], extra: dict, source: str) -> dict:
    counts = {
        split: dict(
            sorted(
                Counter(f"{e['meta']['pair_bug_type']}:{e['meta']['role']}" for e in exs).items()
            )
        )  # fmt: skip
        for split, exs in data.items()
    }
    templates = {split: sorted({e["meta"]["group"] for e in exs}) for split, exs in data.items()}
    chars = [len(SYSTEM_PROMPT) + len(e["prompt"]) + len(json.dumps(e["target"]))
             for exs in data.values() for e in exs]  # fmt: skip
    return {
        "dataset": "qa-auditor-sft-data",
        "plan_version": PLAN_VERSION,
        "prompt_version": PROMPT_VERSION,
        "source": source,
        "test_templates": TEST_TEMPLATES,
        "templates": templates,
        "n_examples": {split: len(exs) for split, exs in data.items()},
        "counts": counts,
        "chars_per_example": {
            "median": statistics.median(chars),
            "p95": sorted(chars)[int(0.95 * (len(chars) - 1))],
            "max": max(chars),
        },
        **extra,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", default="data/auditor/gen-v2/items.jsonl.gz")
    ap.add_argument("--out", default="data/auditor/sft-v2")
    ap.add_argument("--test-pairs", type=int, default=50, help="per flaw type")
    args = ap.parse_args()
    src = ROOT / args.items
    text = gzip.decompress(src.read_bytes()).decode() if src.suffix == ".gz" else src.read_text()
    items = [json.loads(ln) for ln in text.splitlines() if ln.strip()]
    data, extra = build(items, args.test_pairs)

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for split, exs in data.items():
        with (out / f"{split}.jsonl").open("w", encoding="utf-8") as fh:
            for e in exs:
                fh.write(json.dumps(e, ensure_ascii=False) + "\n")
    (out / "system_prompt.txt").write_text(SYSTEM_PROMPT + "\n", encoding="utf-8")
    summary = card(data, extra, args.items)
    (out / "card.json").write_text(json.dumps(summary, indent=1) + "\n")

    results = {}
    for split in ("val", "test"):
        for name, fn in BASELINES.items():
            results[f"{split}/{name}"] = aggregate([score(fn(e), e) for e in data[split]])
    (out / "baselines.json").write_text(json.dumps(results, indent=1, default=str) + "\n")
    print(json.dumps({k: summary[k] for k in ("n_examples", "templates", "chars_per_example")},
                     indent=1))  # fmt: skip
    for key, r in results.items():
        print(f"{key}: verdict accuracy {r['verdict_accuracy']:.3f}, false alarms "
              f"{r['false_alarm_rate']:.3f}, macro F1 {r['macro_f1']:.3f}")  # fmt: skip


if __name__ == "__main__":
    main()
