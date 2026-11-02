"""Extractor SFT data: chat messages, token ids with a loss mask on the answer only, length report.

Imports nothing from the repository, so the Kaggle notebooks can `sys.path.append(<dataset folder>)` and
`from sft_data import ...` (kaggle/extractor_sft/build_dataset.py copies this file into the dataset).

One example = one user turn (instruction + excerpt, `example["prompt"]`) and one assistant turn (the target as
compact JSON). No system prompt: training and serving (vLLM, chat template) see exactly the same text.
"""
import json

IGNORE = -100


def target_text(example) -> str:
    """The assistant answer: the target as one line of compact JSON (as finalize_extractor_data.py measured it)."""
    return json.dumps(example["target"], separators=(",", ":"), ensure_ascii=False)


def prompt_messages(example) -> list:
    return [{"role": "user", "content": example["prompt"]}]


def messages(example) -> list:
    return prompt_messages(example) + [{"role": "assistant", "content": target_text(example)}]


def load_split(folder, split) -> list:
    """<folder>/<split>_final.jsonl (Kaggle may have renamed nothing; a missing file is an error)."""
    import pathlib
    p = pathlib.Path(folder) / f"{split}_final.jsonl"
    with p.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize_examples(tok, examples, max_len: int):
    """-> (rows, report). rows: id, input_ids, labels (IGNORE except the answer and its end-of-turn token),
    attention_mask. Examples longer than max_len are dropped, never truncated. The answer is located by character
    offsets in the rendered chat, so no token boundary between prompt and answer can shift it."""
    rows, lengths, answer_lengths, dropped = [], [], [], []
    for ex in examples:
        prefix = tok.apply_chat_template(prompt_messages(ex), tokenize=False, add_generation_prompt=True)
        full = tok.apply_chat_template(messages(ex), tokenize=False)
        if not full.startswith(prefix):
            raise ValueError(f"chat template is not prefix-consistent for {ex.get('id')}")
        enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
        ids, offsets = enc["input_ids"], enc["offset_mapping"]
        labels = [t if start >= len(prefix) else IGNORE for t, (start, _) in zip(ids, offsets)]
        n_answer = sum(lab != IGNORE for lab in labels)
        if n_answer == 0:
            raise ValueError(f"no answer tokens for {ex.get('id')}")
        if len(ids) > max_len:
            dropped.append((ex.get("id"), len(ids)))
            continue
        lengths.append(len(ids))
        answer_lengths.append(n_answer)
        rows.append({"id": ex.get("id"), "input_ids": ids, "labels": labels, "attention_mask": [1] * len(ids)})
    report = {"examples": len(examples), "kept": len(rows), "dropped_over_max_len": len(dropped),
              "dropped_examples": dropped[:20], "max_len": max_len, "tokens": _stats(lengths),
              "answer_tokens": _stats(answer_lengths),
              "trained_share": round(sum(answer_lengths) / max(1, sum(lengths)), 3)}
    return rows, report


def _stats(xs):
    if not xs:
        return {}
    s = sorted(xs)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"p50": q(.5), "p95": q(.95), "p99": q(.99), "max": s[-1], "total": sum(s)}
