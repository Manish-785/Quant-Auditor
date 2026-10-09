"""Token lengths of the SFT examples with the base model's tokenizer and chat template.

    python scripts/check_token_lengths.py --data data/auditor/sft-v1 \
        [--model Qwen/Qwen3-4B-Instruct-2507] [--max-len 4096]

Needs ``transformers`` and access to the Hugging Face Hub (Kaggle, or your own machine; the
cloud workspace cannot reach it). Prints p50/p95/max tokens per split and how many examples
exceed ``--max-len`` (the SFT config's ``max_seq_length``); exits with 1 if any does, since
a truncated example would cut the target JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.sft import messages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/auditor/sft-v1")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--max-len", type=int, default=4096)
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    too_long = 0
    for split in ("train", "val", "test"):
        path = ROOT / args.data / f"{split}.jsonl"  # relative to the repo, as build_sft_data
        lengths = []
        for line in path.read_text(encoding="utf-8").splitlines():
            ids = tok.apply_chat_template(
                messages(json.loads(line)), tokenize=True, return_dict=False
            )
            if not (isinstance(ids, list) and ids and isinstance(ids[0], int)):
                raise SystemExit(f"unexpected tokenizer output {type(ids)}; check transformers")
            lengths.append(len(ids))
        lengths.sort()
        over = sum(n > args.max_len for n in lengths)
        too_long += over
        p50, p95 = (lengths[int(q * (len(lengths) - 1))] for q in (0.5, 0.95))
        print(f"{split}: n={len(lengths)} p50={p50} p95={p95} max={lengths[-1]} "
              f"over {args.max_len}: {over}")  # fmt: skip
    sys.exit(1 if too_long else 0)


if __name__ == "__main__":
    main()
