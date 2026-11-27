"""Reading tool calls and answers a model wrote as text (the design notes 6.5).

A served model's tool call reaches us as a structured ``tool_calls`` entry only when the
server could parse it. When the model writes invalid JSON inside ``<tool_call>`` tags (most
often code with raw line breaks inside a string), the server passes the text through, and
a model that writes its final answer as JSON in the text (bare or in a ```json fence) has
called no tool at all. These helpers recover both, leniently (raw control characters are
accepted inside strings), and say what was wrong when they cannot, so the environment can
tell the model instead of silently ignoring the turn.
"""

from __future__ import annotations

import json
import re
from typing import Any

TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|\Z)", re.DOTALL)
FENCE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)


def loads_lenient(text: str) -> Any:
    """``json.loads`` that accepts raw newlines and tabs inside strings."""
    return json.loads(text, strict=False)


def _error(e: json.JSONDecodeError) -> str:
    return f"{e.msg} (character {e.pos})"


def calls_from_text(text: str | None) -> tuple[list[tuple[str, dict]], list[str]]:
    """The ``<tool_call>`` blocks in ``text`` as (name, arguments), and the problems with the
    blocks that could not be read."""
    calls: list[tuple[str, dict]] = []
    problems: list[str] = []
    for block in TOOL_CALL.findall(text or ""):
        try:
            obj = loads_lenient(block)
        except json.JSONDecodeError as e:
            problems.append(_error(e))
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            problems.append('a tool call is {"name": ..., "arguments": {...}}')
            continue
        args = obj.get("arguments") or {}
        if isinstance(args, str):
            try:
                args = loads_lenient(args)
            except json.JSONDecodeError as e:
                problems.append(f"arguments of {obj['name']}: {_error(e)}")
                continue
        if not isinstance(args, dict):
            problems.append(f"arguments of {obj['name']} must be an object")
            continue
        calls.append((obj["name"], args))
    return calls, problems


def text_outside_calls(text: str | None) -> str:
    return TOOL_CALL.sub("", text or "").strip()


def answer_from_text(text: str | None) -> dict | None:
    """A ``submit_audit`` answer written as JSON in the text: in a ```json fence, the whole
    text, or the outermost ``{...}`` span. None if there is none with a ``verdict``."""
    text = text or ""
    candidates = [*FENCE.findall(text), text.strip()]
    i, j = text.find("{"), text.rfind("}")
    if 0 <= i < j:
        candidates.append(text[i : j + 1])
    for c in candidates:
        try:
            obj = loads_lenient(c)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            return obj
    return None
