"""Multi-turn SFT examples: teacher trajectories as token ids with an assistant-only loss mask
(the design notes section 6.5).

A trajectory (``scripts/build_trajectories.py``: one JSON line with ``messages`` in the
OpenAI / Qwen tool-calling format) is rendered with the base model's chat template and the
tool specs (``tools.json``), exactly as vLLM renders it when the model is served. The loss is
on the assistant turns only (their text, tool calls and end-of-turn token): the system prompt,
the task, and the tool results are context the model must read, not text it must produce.

Masking does not depend on how a chat template marks assistant turns (Qwen3's template has
no ``{% generation %}`` tags, so TRL's ``assistant_only_loss`` cannot be used with it): the
span of assistant message ``i`` is the difference between the tokens of messages ``0..i`` and
of messages ``0..i-1`` followed by the generation prompt. :func:`tokenize_episode` checks that
each prefix is a prefix of the full token sequence; if not (a template that renders earlier
turns differently once later turns exist), it falls back to finding the ChatML markers
``<|im_start|>assistant`` ... ``<|im_end|>`` in the rendered text and mapping them to tokens by
character offsets, and raises if neither works, so labels are never silently misaligned.

Episodes longer than ``max_len`` are dropped, never truncated (truncation would cut the
final answer). Usage in a training notebook::

    from transformers import AutoTokenizer
    from auditor.sft.multiturn import load_split, tokenize_split

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507")
    episodes, tools = load_split("/kaggle/input/qa-auditor-traj-data", "train")
    rows, report = tokenize_split(tok, episodes, tools, max_len=8192)
    # rows: [{"input_ids", "labels", "attention_mask"}]; labels are -100 outside assistant turns

This file imports nothing from the rest of the repository, so it can also be copied next to
a notebook on its own.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

IGNORE = -100
ASSISTANT_START = "<|im_start|>assistant\n"  # Qwen / ChatML
TURN_END = "<|im_end|>"


def load_split(directory: str | Path, split: str) -> tuple[list[dict], list[dict]]:
    """The episodes of ``<directory>/<split>.jsonl`` and the tool specs (``tools.json``)."""
    d = Path(directory)
    tools = json.loads((d / "tools.json").read_text(encoding="utf-8"))
    lines = (d / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(ln) for ln in lines if ln.strip()], tools


def _ids(tokenizer: Any, messages: Sequence[Mapping], tools: Sequence[Mapping] | None,
         generation_prompt: bool = False) -> list[int]:  # fmt: skip
    out = tokenizer.apply_chat_template(
        list(messages), tools=tools, tokenize=True, add_generation_prompt=generation_prompt
    )
    if isinstance(out, Mapping) or hasattr(out, "input_ids"):  # BatchEncoding (newer versions)
        out = out["input_ids"]
    return [int(t) for t in out]


def _by_prefix(tokenizer: Any, messages: Sequence[Mapping],
               tools: Sequence[Mapping] | None) -> tuple[list[int], list[int]]:  # fmt: skip
    full = _ids(tokenizer, messages, tools)
    labels = [IGNORE] * len(full)
    for i, m in enumerate(messages):
        if m.get("role") != "assistant":
            continue
        start = _ids(tokenizer, messages[:i], tools, generation_prompt=True)
        end = _ids(tokenizer, messages[: i + 1], tools)
        if full[: len(start)] != start or full[: len(end)] != end or len(end) <= len(start):
            raise ValueError(
                f"chat template is not prefix-consistent at message {i}: cannot locate the "
                "assistant turn's tokens"
            )
        labels[len(start) : len(end)] = full[len(start) : len(end)]
    return full, labels


def _by_markers(
    tokenizer: Any,
    messages: Sequence[Mapping],
    tools: Sequence[Mapping] | None,
    start: str = ASSISTANT_START,
    end: str = TURN_END,
) -> tuple[list[int], list[int]]:
    """Assistant spans located in the rendered text (between ``start`` and the next ``end``,
    which is trained on) and mapped to tokens through the tokenizer's character offsets."""
    text = tokenizer.apply_chat_template(list(messages), tools=tools, tokenize=False)
    spans, i = [], 0
    while (j := text.find(start, i)) != -1:
        k = text.find(end, j + len(start))
        if k == -1:
            raise ValueError("an assistant turn has no end marker")
        spans.append((j + len(start), k + len(end)))
        i = k + len(end)
    n_assistant = sum(m.get("role") == "assistant" for m in messages)
    if len(spans) != n_assistant:
        raise ValueError(f"found {len(spans)} assistant markers for {n_assistant} turns")
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    labels = [IGNORE] * len(ids)
    for t, (a, b) in enumerate(offsets):
        if b > a and any(lo <= a and b <= hi for lo, hi in spans):
            labels[t] = int(ids[t])
    return [int(x) for x in ids], labels


def tokenize_episode(
    tokenizer: Any,
    messages: Sequence[Mapping],
    tools: Sequence[Mapping] | None = None,
    method: str = "auto",
) -> dict[str, Any]:
    """``input_ids``, ``labels`` (the token id inside assistant turns, else ``IGNORE``),
    ``attention_mask`` and the ``method`` used: ``"prefix"`` (template prefixes, any chat
    format), ``"markers"`` (Qwen / ChatML ``<|im_start|>assistant`` ... ``<|im_end|>`` in the
    rendered text, mapped by character offsets), or ``"auto"``: prefixes, else markers."""
    if method not in ("auto", "prefix", "markers"):
        raise ValueError(f"unknown method {method!r}")
    used = method
    if method in ("auto", "prefix"):
        try:
            full, labels = _by_prefix(tokenizer, messages, tools)
            used = "prefix"
        except ValueError:
            if method == "prefix":
                raise
            used = "markers"
    if used == "markers":
        full, labels = _by_markers(tokenizer, messages, tools)
    if all(x == IGNORE for x in labels):
        raise ValueError("episode has no assistant turn")
    return {"input_ids": full, "labels": labels, "attention_mask": [1] * len(full),
            "method": used}  # fmt: skip


def tokenize_split(
    tokenizer: Any,
    episodes: Iterable[Mapping],
    tools: Sequence[Mapping] | None,
    max_len: int = 8192,
    method: str = "auto",
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Tokenized episodes no longer than ``max_len`` (each row keeps its ``id``), and a report:
    counts, dropped ids, token-length percentiles and the share of tokens trained on."""
    rows, dropped, lengths, trained, methods = [], [], [], 0, {}
    for ep in episodes:
        r = tokenize_episode(tokenizer, ep["messages"], tools, method)
        methods[r["method"]] = methods.get(r["method"], 0) + 1
        r = {k: v for k, v in r.items() if k != "method"}
        n = len(r["input_ids"])
        lengths.append(n)
        if n > max_len:
            dropped.append(ep.get("id"))
            continue
        trained += sum(x != IGNORE for x in r["labels"])
        rows.append({"id": ep.get("id"), **r})
    lengths.sort()

    def pct(q: float) -> int | None:
        return lengths[min(len(lengths) - 1, int(q * len(lengths)))] if lengths else None

    kept = sum(len(r["input_ids"]) for r in rows)
    report = {"episodes": len(lengths), "kept": len(rows), "dropped_over_max_len": dropped,
              "max_len": max_len, "tokens_p50": pct(0.5), "tokens_p95": pct(0.95),
              "tokens_max": lengths[-1] if lengths else None,
              "trained_token_share": round(trained / kept, 4) if kept else None,
              "methods": methods}  # fmt: skip
    return rows, report
