"""Turn a Jupyter notebook into the code cells the sandbox runs.

Only code cells are kept, in order. IPython-only syntax cannot run in plain Python, so:

* a cell magic: ``%%time``, ``%%timeit``, ``%%capture``, ``%%prun`` keep their body (run once);
  ``%%writefile name`` becomes Python that writes the file; any other (``%%bash``,
  ``%%html``, ...) empties the cell (recorded);
* ``from __future__ import`` lines (Python 2 notebooks) become ``pass``: they do nothing on
  Python 3 but are a SyntaxError after other code;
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
_FUTURE = re.compile(r"^\s*from\s+__future__\s+import\b")
# cell magics whose body is ordinary Python (run once, the magic dropped)
KEEP_BODY = frozenset({"time", "timeit", "capture", "prun"})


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
    first_i = next((i for i, ln in enumerate(lines) if ln.strip()), None)
    first = lines[first_i].strip() if first_i is not None else ""
    if first.startswith("%%"):
        magic = first[2:].split()[0] if first[2:].split() else ""
        if magic in KEEP_BODY:  # %%time etc.: the body runs as plain Python
            lines = lines[:first_i] + [REMOVED] + lines[first_i + 1 :]
            body, removed = strip_ipython("\n".join(lines))
            return body, [first, *removed]
        if magic == "writefile" and len(first.split()) >= 2:
            name = first.split()[-1]
            text = "\n".join(lines[first_i + 1 :]) + "\n"
            return f"open({name!r}, 'w').write({text!r})", [first]
        return "", [source]
    out: list[str] = []
    removed = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        indent = ln[: len(ln) - len(ln.lstrip())]
        if _FUTURE.match(ln):  # Python 2 era: a no-op on Python 3, but illegal after code
            out.append(indent + "pass  # sandbox: removed __future__")
            rest = ln.lstrip()
        elif _IPYTHON_LINE.match(ln) and not _inside_statement("\n".join(out)):
            out.append(indent + REMOVED)
            rest = re.sub(r"^\s*(%+[A-Za-z_]\w*|!)", "", ln)  # the part after the magic
        else:
            out.append(ln)
            i += 1
            continue
        removed.append(ln)
        # a removed statement may continue on the next lines (open brackets, backslash):
        # blank those out too (a blank line is valid at any indentation)
        while i + 1 < len(lines) and _inside_statement(rest):
            i += 1
            rest += "\n" + lines[i]
            out.append("")
            removed.append(lines[i])
        i += 1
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
