"""Turn a Jupyter notebook into the code cells the sandbox runs.

Only code cells are kept, in order. IPython-only syntax cannot run in plain Python, so:

* a cell starting with a cell magic (``%%time``, ``%%bash``, ...) is replaced by an empty cell
  (recorded; ``%%time``/``%%capture`` bodies would run in IPython, but we do not guess which
  magics are harmless);
* a statement starting with ``%name`` (line magic) or ``!cmd`` (shell command) becomes
  ``pass`` at the same indentation, so line numbers and blocks stay intact (recorded); lines
  that continue an expression (``!= x``, ``% 3)``) or sit inside a multi-line string are
  kept. Help syntax (``obj?``) is left alone: a cell that uses it fails with a reported
  SyntaxError.

Reading uses only the JSON structure of the nbformat 4 files (no nbformat dependency).
"""

from __future__ import annotations

import io
import json
import re
import tokenize
from pathlib import Path
from typing import Any

REMOVED = "pass  # sandbox: removed IPython-only line"
# a line magic (%name) or a shell command (!cmd, but not the != operator)
_IPYTHON_LINE = re.compile(r"^\s*(%[A-Za-z]|![^=])")


def _inside_statement(code: str) -> bool:
    """True if ``code`` ends inside an unfinished statement or string (open brackets, a
    backslash continuation, an open triple-quoted string): the next line continues it."""
    try:
        for _ in tokenize.generate_tokens(io.StringIO(code + "\n").readline):
            pass
    except tokenize.TokenError:
        return True
    except (SyntaxError, ValueError):  # broken earlier code: not our problem here
        return False
    return False


def strip_ipython(source: str) -> tuple[str, list[str]]:
    """``source`` with IPython-only lines neutralised, and the removed lines. A line counts
    only if it starts a new statement: ``% 3)`` or ``!= x`` continuing an expression, and text
    inside a multi-line string, are left alone."""
    lines = source.splitlines()
    first = next((ln.strip() for ln in lines if ln.strip()), "")
    if first.startswith("%%"):
        return "", [source]
    out: list[str] = []
    removed = []
    for ln in lines:
        if _IPYTHON_LINE.match(ln) and not _inside_statement("\n".join(out)):
            body = ln.lstrip()
            out.append(ln[: len(ln) - len(body)] + REMOVED)
            removed.append(ln)
        else:
            out.append(ln)
    return "\n".join(out), removed


def notebook_cells(path_or_json: str | Path | dict[str, Any]) -> tuple[list[str], list[str]]:
    """Code cells of a notebook (path, JSON text or parsed dict) with IPython syntax removed,
    and the list of removed lines."""
    if isinstance(path_or_json, dict):
        nb = path_or_json
    else:
        p = Path(path_or_json) if not str(path_or_json).lstrip().startswith("{") else None
        nb = json.loads(p.read_text(encoding="utf-8") if p else str(path_or_json))
    if int(nb.get("nbformat", 0)) != 4:
        raise ValueError(f"only nbformat 4 notebooks are supported, got {nb.get('nbformat')}")
    cells, removed = [], []
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else str(src)
        code, gone = strip_ipython(src)
        cells.append(code)
        removed += gone
    return cells, removed
