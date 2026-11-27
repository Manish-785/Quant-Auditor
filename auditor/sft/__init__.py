"""Auditor SFT data (the design notes sections 5.1, 6 and 8): splits by template, prompts and
targets from generated pairs, scoring, and model-free baselines.

``python scripts/build_sft_data.py --items data/auditor/gen-v2/items.jsonl --out
data/auditor/sft-v2`` writes ``train/val/test.jsonl`` in the shared training-example format,
``system_prompt.txt``, ``card.json`` (counts, versions, prompt sizes) and ``baselines.json``.
"""

from auditor.sft.format import (
    PROMPT_VERSION,
    SYSTEM_PROMPT,
    example,
    messages,
    target,
    target_text,
    trust_grade,
    user_prompt,
)
from auditor.sft.score import aggregate, parse_output, score
from auditor.sft.splits import PLAN_VERSION, TEST_TEMPLATES, plan_cells, split_of

__all__ = [
    "PLAN_VERSION",
    "PROMPT_VERSION",
    "SYSTEM_PROMPT",
    "TEST_TEMPLATES",
    "aggregate",
    "example",
    "messages",
    "parse_output",
    "plan_cells",
    "score",
    "split_of",
    "target",
    "target_text",
    "trust_grade",
    "user_prompt",
]
