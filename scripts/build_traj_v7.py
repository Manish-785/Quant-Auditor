"""Build trajectory dataset v7 (v7_negatives_plan.md Step 2).

Turns the generated negative snippets into code-only episodes and combines them
with the existing traj-v6 dataset:
- Takes negative items from data/auditor/neg-v1/items.jsonl
- Converts each into a code-only episode with numbered lines and submit_audit tool call
- Splits ~10% into val (hash(id) % 10 == 0) and ~90% into train
- Merges with data/auditor/traj-v6/train.jsonl and val.jsonl
- Shuffles with fixed seed
- Copies tools.json and card.json, updating counts in card.json
- Validates side-by-side structural equivalence with traj-v6 code-only episodes
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import zlib
from pathlib import Path
from typing import Any


KIND_DESCRIPTIONS = {
    "data_exploration": "It loads price data, describes distributions, and resamples time series bars.",
    "return_statistics": "It computes daily returns, annualized volatility, drawdowns, and cross-asset correlation statistics.",
    "factor_analysis": "It calculates technical factor scores and measures rank Information Coefficients against forward returns.",
    "model_fit_no_trade": "It fits a descriptive statistical model on historical returns and prints fit metrics.",
    "portfolio_math": "It computes asset allocation weights and risk contributions for a single snapshot date.",
    "data_engineering": "It consolidates market feeds, adjusts for corporate actions, and audits OHLCV hygiene.",
}


def numbered(code: str) -> str:
    """Format code with right-aligned line numbers matching auditor/sft/format.py."""
    lines = code.splitlines()
    width = len(str(len(lines)))
    return "\n".join(f"{i:>{width}}| {ln}" for i, ln in enumerate(lines, 1))


def find_cost_line(code: str) -> str:
    """Locate the line that charges/subtracts transaction costs in a clean backtest."""
    lines = code.splitlines()
    for i, line in enumerate(lines, 1):
        if any(pat in line for pat in [
            "cost =", "costs =", "fees =", "rebalance_cost =", "COMMISSION_PER_TRADE",
            "cost = ", "costs = ", "fees = ", "rebalance_cost = ", "costs = weight_diff",
        ]):
            return f"line {i}"
    for i, line in enumerate(lines, 1):
        if ("cost" in line.lower() or "fee" in line.lower()) and ("=" in line):
            return f"line {i}"
    return "the cost calculation"


def build_user_message(code: str) -> str:
    """Build exact code-only user prompt matching traj-v6 / auditor.env.env."""
    return (
        f"Audit this backtest.\n\nCode:\n```python\n{numbered(code)}\n```\n\n"
        f"It printed:\n```\n(nothing)\n```\n"
        f"The code could not be run here (missing data or libraries); tools are unavailable.\n\n"
        f"Variables after the run: none"
    )


def build_assistant_message(item: dict[str, Any]) -> tuple[str, list[dict]]:
    """Build assistant response and submit_audit tool call."""
    kind = item["kind"]
    trades = item["trades"]
    code = item["code"]

    if not trades:
        desc = KIND_DESCRIPTIONS.get(kind, f"It carries out {kind.replace('_', ' ')}.")
        content = (
            f"The code cannot be run here, so I audit it by reading. {desc} "
            f"It computes no positions and no strategy returns, so no backtest flaw applies.\n"
            f"No flaw."
        )
    else:
        cost_line = find_cost_line(code)
        content = (
            "The code cannot be run here, so I audit it by reading. Going through each place:\n"
            f"- Costs: {cost_line} subtracts trading costs: ok\n"
            "- Fill: positions are lagged so the trade follows the signal bar: ok\n"
            "- Universe: a fixed ETF list, not chosen on later returns: ok\n"
            "- Parameters: fixed in advance, no search: ok\n"
            "No flaw."
        )

    tool_calls = [
        {
            "id": "call_1",
            "type": "function",
            "function": {
                "name": "submit_audit",
                "arguments": json.dumps({
                    "verdict": "clean",
                    "findings": [],
                    "trust_grade": "A",
                })
            }
        }
    ]
    return content, tool_calls


def item_to_episode(item: dict[str, Any], system_prompt: str, split: str) -> dict[str, Any]:
    """Convert negative item into full episode dictionary."""
    asst_content, tool_calls = build_assistant_message(item)
    user_msg = build_user_message(item["code"])

    return {
        "id": item["id"],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": asst_content, "tool_calls": tool_calls},
        ],
        "meta": {
            "split": split,
            "template": f"neg_{item['kind']}",
            "role": "control",
            "pair_bug_type": "none",
            "n_calls": 0,
            "runnable": False,
            "grounded": True,
            "seconds": 0.0,
        }
    }


def compare_episodes(ref_ep: dict[str, Any], neg_ep: dict[str, Any]) -> None:
    """Verify structural equivalence between traj-v6 and traj-v7 code-only episodes."""
    assert len(ref_ep["messages"]) == len(neg_ep["messages"]) == 3, "Message count mismatch"
    assert ref_ep["messages"][0]["role"] == neg_ep["messages"][0]["role"] == "system"
    assert ref_ep["messages"][0]["content"] == neg_ep["messages"][0]["content"], "System prompt mismatch"
    assert ref_ep["messages"][1]["role"] == neg_ep["messages"][1]["role"] == "user"
    assert "Variables after the run: none" in neg_ep["messages"][1]["content"]
    assert "The code could not be run here" in neg_ep["messages"][1]["content"]
    assert ref_ep["messages"][2]["role"] == neg_ep["messages"][2]["role"] == "assistant"
    assert "tool_calls" in neg_ep["messages"][2]
    assert neg_ep["messages"][2]["tool_calls"][0]["function"]["name"] == "submit_audit"
    call_args = json.loads(neg_ep["messages"][2]["tool_calls"][0]["function"]["arguments"])
    assert call_args["verdict"] == "clean"
    assert call_args["findings"] == []
    assert call_args["trust_grade"] == "A"
    assert neg_ep["meta"]["runnable"] is False
    assert neg_ep["meta"]["grounded"] is True


def main():
    parser = argparse.ArgumentParser(description="Turn negative snippets into traj-v7 training episodes")
    parser.add_argument("--negatives", type=str, default="data/auditor/neg-v1/items.jsonl",
                        help="Path to negatives items.jsonl")
    parser.add_argument("--v6", type=str, default="data/auditor/traj-v6",
                        help="Path to traj-v6 directory")
    parser.add_argument("--out", type=str, default="data/auditor/traj-v7",
                        help="Output directory for traj-v7")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed for shuffling")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    v6_dir = Path(args.v6)

    # 1. Load traj-v6 files
    print(f"Loading traj-v6 from {v6_dir}...")
    with open(v6_dir / "train.jsonl", encoding="utf-8") as f:
        v6_train = [json.loads(line) for line in f]
    with open(v6_dir / "val.jsonl", encoding="utf-8") as f:
        v6_val = [json.loads(line) for line in f]
    with open(v6_dir / "card.json", encoding="utf-8") as f:
        card = json.load(f)

    system_prompt = card["system_prompt"]
    print(f"Loaded traj-v6: train={len(v6_train)}, val={len(v6_val)}")

    # Find reference code-only episode from traj-v6
    ref_code_only = next(ep for ep in v6_train if ep.get("meta", {}).get("runnable") is False)

    # 2. Load negative items and build episodes
    print(f"Loading negative items from {args.negatives}...")
    with open(args.negatives, encoding="utf-8") as f:
        neg_items = [json.loads(line) for line in f]

    neg_train_eps = []
    neg_val_eps = []

    for item in neg_items:
        # 10% in val (by hash(id) % 10 == 0), rest in train
        is_val = (zlib.crc32(item["id"].encode("utf-8")) % 10 == 0)
        split = "val" if is_val else "train"
        ep = item_to_episode(item, system_prompt, split)

        if is_val:
            neg_val_eps.append(ep)
        else:
            neg_train_eps.append(ep)

    print(f"Constructed negative episodes: train={len(neg_train_eps)}, val={len(neg_val_eps)}")

    # 3. Structural checks
    print("Running side-by-side verification with traj-v6 code-only reference...")
    for sample in (neg_train_eps[:3] + neg_val_eps[:3]):
        compare_episodes(ref_code_only, sample)
    print("Structural verification passed!")

    # 4. Merge and shuffle
    print(f"Merging with fixed seed {args.seed}...")
    rng = random.Random(args.seed)

    v7_train = list(v6_train) + neg_train_eps
    v7_val = list(v6_val) + neg_val_eps

    rng.shuffle(v7_train)
    rng.shuffle(v7_val)

    # 5. Write outputs
    train_path = out_dir / "train.jsonl"
    val_path = out_dir / "val.jsonl"

    print(f"Writing {len(v7_train)} episodes to {train_path}...")
    with open(train_path, "w", encoding="utf-8") as f:
        for ep in v7_train:
            f.write(json.dumps(ep) + "\n")

    print(f"Writing {len(v7_val)} episodes to {val_path}...")
    with open(val_path, "w", encoding="utf-8") as f:
        for ep in v7_val:
            f.write(json.dumps(ep) + "\n")

    # 6. Copy tools.json and update card.json
    shutil.copy2(v6_dir / "tools.json", out_dir / "tools.json")

    # Update card
    if "data/auditor/neg-v1/items.jsonl" not in card["source"]:
        card["source"].append("data/auditor/neg-v1/items.jsonl")

    card["counts"]["train"]["none:control"] = len(neg_train_eps)
    card["counts"]["train"]["code_only_episodes"] += len(neg_train_eps)

    card["counts"]["val"]["none:control"] = len(neg_val_eps)
    card["counts"]["val"]["code_only_episodes"] += len(neg_val_eps)

    card_path = out_dir / "card.json"
    with open(card_path, "w", encoding="utf-8") as f:
        json.dump(card, f, indent=1)

    print(f"Updated card saved to {card_path}")

    # Summary
    neg_share_train = len(neg_train_eps) / len(v7_train)
    neg_share_val = len(neg_val_eps) / len(v7_val)
    print("\n--- traj-v7 Dataset Summary ---")
    print(f"Train episodes: {len(v7_train)} (v6: {len(v6_train)} + negatives: {len(neg_train_eps)}, {neg_share_train:.1%} negatives)")
    print(f"Val episodes:   {len(v7_val)} (v6: {len(v6_val)} + negatives: {len(neg_val_eps)}, {neg_share_val:.1%} negatives)")
    print(f"Code-only episodes: train={card['counts']['train']['code_only_episodes']}, val={card['counts']['val']['code_only_episodes']}")
    print("Step 2 completed successfully!")


if __name__ == "__main__":
    main()
