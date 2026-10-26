"""Audit cases: real notebooks and template instances, as :class:`auditor.env.tools.Case`.

A template instance becomes the code a notebook author would have written: its rendered
code (what the auditor sees, line numbers as in the item's labels) plus one hidden setup cell
that loads ``prices`` through ``yfinance`` (served by the sandbox's data stand-in, so the
truncation test can cut it like any notebook's data) and puts it in the format the template
code reads.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from auditor.env.tools import Case
from auditor.sandbox.notebook import notebook_cells

PRICES_SETUP = """import pandas as pd
import yfinance as yf

_tickers = {tickers!r}
_raw = yf.download(_tickers, auto_adjust=False, group_by="ticker", multi_level_index=True)
_frames = []
for _t in _tickers:
    _d = _raw[_t].dropna(how="all")
    _f = _d["Adj Close"] / _d["Close"]
    _frames.append(pd.DataFrame({{
        "open": _d["Open"] * _f, "high": _d["High"] * _f, "low": _d["Low"] * _f,
        "close": _d["Adj Close"], "volume": _d["Volume"], "ticker": _t}}, index=_d.index))
prices = pd.concat(_frames).rename_axis("date").set_index("ticker", append=True).sort_index()
del _raw, _frames, _d, _f, _t, _tickers
"""


# fundamental templates also read the fundamentals table, served by the data stand-in as it
# was public on the truncation test's cut date
FUNDAMENTALS_SETUP = """import _qa_datashim

fundamentals = _qa_datashim.fundamentals()
"""


def template_case(instance: Any, knobs: Mapping[str, Any] | None = None, **kw: Any) -> Case:
    """The case for a :class:`auditor.templates.TemplateInstance` rendered with ``knobs``
    (default: its own)."""
    from auditor.universe import ALL_TICKERS

    k = instance.knobs(**(knobs or {}))
    # every universe ticker, not only the template's: a patch may switch the universe
    tickers = sorted({*instance.template.tickers(instance.params, k), *ALL_TICKERS})
    code = instance.render(**k).text
    setup = [PRICES_SETUP.format(tickers=tickers)]
    if "fundamentals" in instance.template.data:
        from auditor.fundamentals import FUNDAMENTALS_PATH

        setup.append(FUNDAMENTALS_SETUP)
        kw.setdefault("fundamentals", str(FUNDAMENTALS_PATH))
    return Case(cells=[code], setup=setup, **kw)


def item_case(item: Mapping[str, Any], **kw: Any) -> Case:
    """The case for a generated item (``auditor.inject`` output): same code and labels."""
    from auditor.templates import ALL_TEMPLATES, TemplateInstance

    t = ALL_TEMPLATES[item["template"]]
    inst = TemplateInstance(t, item["params"], item["knobs"])
    case = template_case(inst, item["knobs"], **kw)
    if case.code != item["code"]:
        raise ValueError(f"{item['id']}: re-rendered code differs from the item")
    return case


def read_items(path: str | Path) -> list[dict[str, Any]]:
    """Generated items from ``items.jsonl`` or ``items.jsonl.gz``."""
    import gzip
    import json

    path = Path(path)
    raw = path.read_bytes()
    text = gzip.decompress(raw).decode() if path.suffix == ".gz" else raw.decode()
    return [json.loads(ln) for ln in text.splitlines() if ln.strip()]


def folder_files(notebook: str | Path, max_bytes: float = 20e6, max_files: int = 200) -> dict:
    """The files in a notebook's folder (data, helper modules) to copy next to it in the
    sandbox: other notebooks, ``.git`` and files over ``max_bytes`` left out."""
    nb = Path(notebook)
    files = {}
    for f in sorted(nb.parent.rglob("*")):
        if len(files) >= max_files:
            break
        if (
            f.is_file()
            and f.suffix != ".ipynb"
            and ".git" not in f.relative_to(nb.parent).parts
            and f.stat().st_size < max_bytes
        ):
            files[f.relative_to(nb.parent).as_posix()] = f
    return files


def notebook_case(path: str | Path, **kw: Any) -> Case:
    """The case for a real notebook (code cells, IPython-only lines removed). The auditor
    sees the cells joined with newlines; the files in the notebook's folder are copied next
    to it unless ``files`` is given."""
    cells, _ = notebook_cells(path)
    kw.setdefault("files", folder_files(path))
    return Case(cells=cells, **kw)
