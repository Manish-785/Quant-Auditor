"""Assistant-only loss masks for multi-turn SFT (auditor.sft.multiturn), with a stand-in
tokenizer whose chat template follows Qwen's layout (``<|im_start|>role ... <|im_end|>``)."""

import json

import pytest

jinja2 = pytest.importorskip("jinja2")

from auditor.sft.multiturn import IGNORE, tokenize_episode, tokenize_split  # noqa: E402

QWEN_LIKE = (
    "{% if tools %}<|im_start|>system\n{{ messages[0].content }}\n# Tools\n{{ tools | tojson }}"
    "<|im_end|>\n{% endif %}"
    "{% for m in messages %}{% if m.role == 'system' %}{% if not tools %}<|im_start|>system\n"
    "{{ m.content }}<|im_end|>\n{% endif %}"
    "{% elif m.role == 'assistant' %}<|im_start|>assistant\n{{ m.content }}"
    '{% for c in m.tool_calls or [] %}\n<tool_call>\n{"name": "{{ c.function.name }}", '
    '"arguments": {{ c.function.arguments }}}\n</tool_call>{% endfor %}<|im_end|>\n'
    "{% elif m.role == 'tool' %}<|im_start|>user\n<tool_response>\n{{ m.content }}\n"
    "</tool_response><|im_end|>\n"
    "{% else %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


class CharTokenizer:
    """One token per character; renders with a jinja chat template."""

    def __init__(self, template: str = QWEN_LIKE):
        self.t = jinja2.Environment().from_string(template)

    def render(self, messages, tools=None, add_generation_prompt=False):
        return self.t.render(messages=messages, tools=tools,
                             add_generation_prompt=add_generation_prompt)  # fmt: skip

    def apply_chat_template(self, messages, tools=None, tokenize=True, add_generation_prompt=False):
        text = self.render(messages, tools, add_generation_prompt)
        return [ord(c) for c in text] if tokenize else text


def _call(i, name, args):
    return {"id": f"call_{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}  # fmt: skip


EPISODE = [
    {"role": "system", "content": "You audit backtests."},
    {"role": "user", "content": "Audit this backtest."},
    {"role": "assistant", "content": "First check.",
     "tool_calls": [_call(1, "truncation_test", {})]},
    {"role": "tool", "tool_call_id": "call_1", "name": "truncation_test",
     "content": json.dumps({"call": 1, "status": "ok"})},
    {"role": "assistant", "content": "Submitting.",
     "tool_calls": [_call(2, "submit_audit", {"verdict": "clean", "findings": []})]},
]  # fmt: skip
TOOLS = [{"type": "function", "function": {"name": "truncation_test", "parameters": {}}}]


def _text(ids):
    return "".join(chr(i) for i in ids)


def test_labels_cover_exactly_the_assistant_turns():
    tok = CharTokenizer()
    r = tokenize_episode(tok, EPISODE, TOOLS)
    assert len(r["input_ids"]) == len(r["labels"]) == len(r["attention_mask"])
    trained = _text(t for t, lab in zip(r["input_ids"], r["labels"], strict=True) if lab != IGNORE)
    assert trained.count("<|im_end|>") == 2  # each assistant turn ends with its end token
    assert "First check." in trained and '"verdict": "clean"' in trained
    for context in ("You audit backtests.", "Audit this backtest.", '"status": "ok"',
                    "<|im_start|>assistant"):  # fmt: skip
        assert context not in trained
    assert _text(r["input_ids"]) == tok.render(EPISODE, TOOLS)


def test_long_episodes_are_dropped_not_truncated():
    tok = CharTokenizer()
    n = len(tokenize_episode(tok, EPISODE, TOOLS)["input_ids"])
    eps = [{"id": "short", "messages": EPISODE},
           {"id": "long", "messages": [*EPISODE[:1], {"role": "user", "content": "x" * 500},
                                       *EPISODE[2:]]}]  # fmt: skip
    rows, report = tokenize_split(tok, eps, TOOLS, max_len=n)
    assert [r["id"] for r in rows] == ["short"]
    assert report["dropped_over_max_len"] == ["long"] and report["kept"] == 1
    assert 0 < report["trained_token_share"] < 1


def test_a_template_that_rewrites_earlier_turns_is_refused():
    # renders the last assistant turn differently from earlier ones (as thinking templates do)
    bad = QWEN_LIKE.replace(
        "<|im_start|>assistant\n{{ m.content }}",
        "<|im_start|>assistant\n{% if loop.last %}LAST {% endif %}{{ m.content }}",
    )
    with pytest.raises(ValueError, match="prefix-consistent"):
        tokenize_episode(CharTokenizer(bad), EPISODE, TOOLS)


def test_trajectory_files_use_string_contents_and_json_arguments():
    """What the chat template and vLLM expect: every content a string, tool-call arguments a
    JSON object encoded as a string (the form the served model emits)."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[2] / "data" / "auditor" / "traj-v2" / "train.jsonl"
    if not path.exists():
        pytest.skip("traj-v2 not built here")
    for line in path.read_text(encoding="utf-8").splitlines()[:200]:
        for m in json.loads(line)["messages"]:
            assert isinstance(m.get("content"), str)
            for c in m.get("tool_calls") or []:
                assert isinstance(json.loads(c["function"]["arguments"]), dict)
