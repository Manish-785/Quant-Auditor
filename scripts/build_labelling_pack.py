"""The labelling pack for the second real-notebook test set (the design notes 9: the real-world test).

    python scripts/build_labelling_pack.py --repos CLONES [--out data/real/labelling] \
        [--labellers manish arpita] [--double 20]

Takes the backtest-like notebooks of ``report/tables/notebook_feasibility.csv`` that are not
among the 30 audited ones (``data/real/audited30.csv``) and writes, for hand labelling:

* ``notebooks/<id>.html``: one page per notebook, the code as the auditor sees it (IPython
  lines removed, cells joined, the auditor's line numbers), with the markdown cells and the
  saved outputs (text only, cut) in between, and the notebook's library, platform and data;
* ``index.html``: all notebooks, with their labeller, double-label flag and similar notebooks;
* ``labels_<name>.xlsx``: one sheet per labeller, with drop-down cells for every flaw type;
* the 29 audited notebooks again (``set`` = recheck, their own ids): labelled under the
  written rules, which define same-bar fill as the taxonomy does and cover every flaw type
  (the first audit did not); the two label sets are compared, not mixed;
* ``assignment.csv``: who labels what. ``--double`` notebooks (spread over the repositories)
  are labelled by every labeller, for the agreement between labellers; the rest are split
  between them, alternating within each repository.

No model output is in the pack: the labels must not depend on any auditor (Claude Sonnet is
one of the compared models). ``data/real/labelling_guide.md`` says how to label (rendered
into the pack as ``guide.html``);
``scripts/merge_labels.py`` merges the sheets into ``data/real/audited_v2.csv``.
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
import sys
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FIRST_ID = 101  # the first 30 are 1-30
OUTPUT_LINES = 30  # saved output lines shown per cell
SIMILAR = 0.6  # Jaccard similarity of code lines above which two notebooks are flagged

# copies left out of the test set (one representative kept), so a template filled in for
# several datasets or a re-posted study is not counted several times
SKIP = {
    **{f"quantopian_research_public/notebooks/data/quandl.cboe_{d}/notebook.ipynb":
       "the Quantopian dataset-demo template of quandl.cboe_rvx, filled in for another dataset"
       for d in ("skew", "vix", "vvix", "vxfxi", "vxn", "vxv", "vxxle")},
    "quantopian_research_public/research/Markowitz-Quantopian-Research.ipynb":
        "identical to drafts/Markowitz-Quantopian-Research.ipynb",
    "quantopian_research_public/research/Markowitz-blog.ipynb":
        "blog version of drafts/Markowitz-Quantopian-Research.ipynb",
    "quantopian_research_public/research/Markowitz-blog-plotly.ipynb":
        "blog version of the Stanford Markowitz lecture notebook",
    "enzoampil_fastquant/lessons/fastquant_lesson2_backtest_your_trading_strategy.ipynb":
        "the same lesson as audited notebook 6 (the dated blog version of lesson 2)",
}  # fmt: skip
YES_NO_UNCLEAR = ["yes", "no", "unclear"]
COLUMNS = [  # (name, allowed values or None for free text, width)
    ("id", None, 6), ("set", None, 8), ("repo", None, 22), ("notebook", None, 34), ("page", None, 16),
    ("labeller", None, 10), ("double_label", None, 8), ("similar_to", None, 12),
    ("simulates_pnl", ["yes", "no"], 9),
    ("costs", ["present", "missing", "n.a."], 9),
    ("same_bar_fill", YES_NO_UNCLEAR + ["n.a."], 9),
    ("lookahead_shift", YES_NO_UNCLEAR, 9),
    ("fwd_label_overlap", YES_NO_UNCLEAR + ["n.a."], 9),
    ("shuffled_cv", YES_NO_UNCLEAR + ["n.a."], 9),
    ("full_sample_fit", YES_NO_UNCLEAR, 9),
    ("in_sample_report", YES_NO_UNCLEAR, 9),
    ("hindsight_universe", YES_NO_UNCLEAR, 9),
    ("publication_lag", YES_NO_UNCLEAR + ["n.a."], 9),
    ("evidence", None, 30), ("notes", None, 50), ("minutes", None, 8),
]  # fmt: skip

CSS = """
:root { --bg:#fbfbf9; --fg:#1d1d1b; --muted:#6b6b66; --line:#e4e3de; --code:#f3f2ee;
        --md:#f7f5ee; --out:#eef3f1; --accent:#2f5f8a; }
@media (prefers-color-scheme: dark) { :root { --bg:#181817; --fg:#e8e6e1; --muted:#9a988f;
        --line:#33322f; --code:#222220; --md:#24231f; --out:#1f2725; --accent:#86b3db; } }
body { background:var(--bg); color:var(--fg); font:15px/1.5 system-ui, sans-serif;
       margin:0 auto; max-width:1100px; padding:16px; }
a { color:var(--accent); } h1 { font-size:20px; margin:0 0 4px; }
.meta { color:var(--muted); font-size:13px; margin-bottom:16px; }
.meta b { color:var(--fg); font-weight:600; }
.cell { border:1px solid var(--line); border-radius:6px; margin:10px 0; overflow:hidden; }
.cell .head { font-size:12px; color:var(--muted); padding:4px 10px; border-bottom:1px solid var(--line); }
pre { margin:0; padding:8px 10px; overflow-x:auto; font:13px/1.45 ui-monospace, Consolas, monospace; }
.code pre { background:var(--code); } .md pre { background:var(--md); white-space:pre-wrap; }
.out pre { background:var(--out); white-space:pre-wrap; }
.ln { color:var(--muted); user-select:none; display:inline-block; width:4.5em; }
table { border-collapse:collapse; width:100%; font-size:13px; }
th, td { border-bottom:1px solid var(--line); padding:5px 6px; text-align:left; vertical-align:top; }
th { position:sticky; top:0; background:var(--bg); }
.tag { font-size:11px; border:1px solid var(--line); border-radius:4px; padding:0 4px; }
"""


def _text(src) -> str:
    return "".join(src) if isinstance(src, list) else str(src or "")


def render(nb_path: Path) -> tuple[str, list[str], int]:
    """HTML of the notebook's cells, the code lines as the auditor sees them, and the
    number of code lines."""
    from auditor.sandbox.notebook import strip_ipython

    try:
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
    except (ValueError, UnicodeDecodeError) as e:
        return f"<p>Could not read this notebook: {html.escape(str(e))}</p>", [], 0
    cells = nb.get("cells")
    if cells is None:  # nbformat 3
        cells = [c for ws in nb.get("worksheets", []) for c in ws.get("cells", [])]
    parts, code_lines, n_code = [], [], 0
    line = 1
    for k, cell in enumerate(cells, 1):
        kind = cell.get("cell_type")
        src = _text(cell.get("source", cell.get("input", "")))
        if kind == "markdown" or kind == "heading":
            if src.strip():
                parts.append(f'<div class="cell md"><div class="head">cell {k} · text</div>'
                             f"<pre>{html.escape(src)}</pre></div>")  # fmt: skip
            continue
        if kind != "code":
            continue
        code, _ = strip_ipython(src)
        rows = code.split("\n")
        n_code += 1
        numbered = "\n".join(f'<span class="ln">{line + i:>4} </span>{html.escape(r)}'
                             for i, r in enumerate(rows))  # fmt: skip
        parts.append(f'<div class="cell code"><div class="head">cell {k} · code · lines '
                     f"{line}-{line + len(rows) - 1}</div><pre>{numbered}</pre></div>")  # fmt: skip
        code_lines += rows
        line += len(rows)
        outs = []
        for o in cell.get("outputs", []):
            if o.get("output_type") == "stream":
                outs.append(_text(o.get("text")))
            elif o.get("output_type") in ("execute_result", "display_data", "pyout"):
                data = o.get("data", o)
                if "text/plain" in data or "text" in data:
                    outs.append(_text(data.get("text/plain", data.get("text"))))
                elif any(k.startswith("image/") for k in data) or "png" in data:
                    outs.append("[figure]")
            elif o.get("output_type") in ("error", "pyerr"):
                outs.append(f"[error] {o.get('ename')}: {o.get('evalue')}")
        if outs:
            text = "\n".join(outs).splitlines()
            more = f"\n... ({len(text) - OUTPUT_LINES} more lines)" if len(text) > OUTPUT_LINES else ""
            parts.append(f'<div class="cell out"><div class="head">cell {k} · saved output</div>'
                         f"<pre>{html.escape(chr(10).join(text[:OUTPUT_LINES]) + more)}</pre></div>")  # fmt: skip
    return "\n".join(parts), code_lines, n_code


def _norm(lines: list[str]) -> set[str]:
    return {re.sub(r"\s+", " ", ln.strip()) for ln in lines
            if ln.strip() and not ln.strip().startswith("#") and len(ln.strip()) > 8}  # fmt: skip


def similar_groups(code: dict[str, set[str]]) -> dict[str, list[str]]:
    keys = sorted(code)
    out: dict[str, list[str]] = defaultdict(list)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            if code[a] and code[b]:
                j = len(code[a] & code[b]) / len(code[a] | code[b])
                if j >= SIMILAR:
                    out[a].append(b)
                    out[b].append(a)
    return out


def assign(rows: list[dict], labellers: list[str], n_double: int) -> None:
    """Every labeller gets the double-labelled notebooks (spread over the repositories, in a
    fixed hashed order); the rest alternate between labellers within each repository."""
    by_repo: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)
    for rs in by_repo.values():
        rs.sort(key=lambda r: zlib.crc32(r["path"].encode()))
    # round-robin over repositories for the double-labelled ones
    double, k = [], 0
    queues = {repo: list(rs) for repo, rs in sorted(by_repo.items())}
    while len(double) < n_double and any(queues.values()):
        repo = sorted(queues)[k % len(queues)]
        if queues[repo]:
            double.append(queues[repo].pop(0))
        k += 1
    for r in double:
        r["double_label"], r["labeller"] = "yes", "all"
    turn = 0
    for repo in sorted(queues):
        for r in queues[repo]:
            r["double_label"], r["labeller"] = "no", labellers[turn % len(labellers)]
            turn += 1


def write_sheet(path: Path, rows: list[dict]) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    ws.append([c for c, _, _ in COLUMNS])
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for r in rows:
        ws.append([r.get(c, "") for c, _, _ in COLUMNS])
        link = ws.cell(row=ws.max_row, column=[c for c, _, _ in COLUMNS].index("page") + 1)
        link.hyperlink = r["page"]
        link.font = Font(color="2F5F8A", underline="single")
    fill = PatternFill("solid", fgColor="FFF7E0")
    for j, (name, allowed, width) in enumerate(COLUMNS, 1):
        letter = ws.cell(row=1, column=j).column_letter
        ws.column_dimensions[letter].width = width
        if allowed:
            dv = DataValidation(type="list", formula1='"' + ",".join(allowed) + '"', allow_blank=True)
            dv.error, dv.errorTitle = f"Use one of: {', '.join(allowed)}", "Not an allowed value"
            ws.add_data_validation(dv)
            dv.add(f"{letter}2:{letter}{ws.max_row}")
        if allowed or name in ("evidence", "notes", "minutes"):
            for i in range(2, ws.max_row + 1):
                ws.cell(row=i, column=j).fill = fill
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = ws.dimensions
    help_ws = wb.create_sheet("columns")
    help_ws.append(["column", "values", "meaning (see docs/labelling_guide.md)"])
    meaning = {
        "simulates_pnl": "the notebook computes a profit/return series of a trading rule",
        "costs": "commissions/fees/spread/slippage are applied to that series (n.a. if no P&L)",
        "same_bar_fill": "orders fill at the close of the bar whose close produced the signal",
        "lookahead_shift": "the signal or position uses data from after the decision time",
        "fwd_label_overlap": "forward-looking ML labels reach across the train/test boundary",
        "shuffled_cv": "a shuffled (random) train/test split or CV on time series",
        "full_sample_fit": "parameters, scalers, models or hedge ratios fitted on the full sample",
        "in_sample_report": "parameters chosen on the same data the result is reported on",
        "hindsight_universe": "assets picked with hindsight (today's winners, survivors only)",
        "publication_lag": "fundamental data used before it was published (n.a. if none used)",
        "evidence": "cells/lines that show each 'yes', e.g. 'fill: cell 12 l.140'",
        "notes": "anything a reader needs: library defaults relied on, doubts",
        "minutes": "minutes spent (for the paper's labelling-cost note)",
    }
    for name, allowed, _ in COLUMNS:
        if name in meaning:
            help_ws.append([name, ", ".join(allowed or []), meaning[name]])
    for letter, width in (("A", 20), ("B", 26), ("C", 90)):
        help_ws.column_dimensions[letter].width = width
    wb.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", required=True, help="the cloned notebook repositories")
    ap.add_argument("--out", default="data/real/labelling")
    ap.add_argument("--labellers", nargs="+", default=["manish", "arpita"])
    ap.add_argument("--double", type=int, default=20, help="notebooks every labeller labels")
    ap.add_argument("--second", default=None,
                    help="a second labeller who labels only the double-labelled notebooks "
                         "(for the agreement), when one person labels everything else")  # fmt: skip
    args = ap.parse_args()
    repos, out = Path(args.repos), ROOT / args.out
    (out / "notebooks").mkdir(parents=True, exist_ok=True)

    with (ROOT / "report" / "tables" / "notebook_feasibility.csv").open(encoding="utf-8") as fh:
        feas = list(csv.DictReader(fh))
    with (ROOT / "data" / "real" / "audited30.csv").open(encoding="utf-8") as fh:
        audited = list(csv.DictReader(fh))
    done = {r["path"] for r in audited}
    todo = sorted((r for r in feas if r["path"] not in done and r["path"] not in SKIP),
                  key=lambda r: r["path"])  # fmt: skip
    with (out / "skipped.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["path", "reason"])
        w.writerows(sorted(SKIP.items()))

    # the 29 audited notebooks are labelled again under the written rules ("recheck"): the
    # first audit used a looser same-bar-fill rule than the taxonomy and checked only three
    # flaw types; the two label sets are compared, never mixed
    recheck = [dict(r, library="", platform="", data="") for r in audited if r["in_eval"] == "True"]
    feas_by_path = {r["path"]: r for r in feas}
    for r in recheck:
        r.update({k: feas_by_path.get(r["path"], {}).get(k, "") for k in ("library", "platform", "data")})
    rows, code = [], {}
    jobs = [(FIRST_ID + k, r, "new") for k, r in enumerate(todo)]
    jobs += [(int(r["id"]), r, "recheck") for r in recheck]
    for nid, r, kind in jobs:
        body, lines, n_code = render(repos / r["path"])
        name = Path(r["path"]).stem
        page = f"notebooks/{nid}.html"
        meta = (f"<b>{html.escape(r['repo'])}</b> · {html.escape(r['path'])}<br>library "
                f"<b>{html.escape(r['library'] or '?')}</b> · platform "
                f"<b>{html.escape(r['platform'] or 'none')}</b> · data "
                f"<b>{html.escape(r['data'] or '?')}</b> · {n_code} code cells, "
                f"{len(lines)} code lines")  # fmt: skip
        (out / page).write_text(
            f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
            f"initial-scale=1'><title>{nid} {html.escape(name)}</title><style>{CSS}</style>"
            f"<p><a href='../index.html'>&larr; all notebooks</a> · "
            f"<a href='../guide.html'>labelling guide</a></p>"
            f"<h1>{nid} · {html.escape(name)}</h1><div class='meta'>{meta}</div>{body}",
            encoding="utf-8")  # fmt: skip
        rows.append({"id": nid, "set": kind, "repo": r["repo"], "notebook": name,
                     "path": r["path"], "page": page, "library": r["library"],
                     "platform": r["platform"]})  # fmt: skip
        code[str(nid) if kind == "new" else f"a{nid}"] = _norm(lines)
    groups = similar_groups(code)
    for r in rows:
        key = str(r["id"]) if r["set"] == "new" else f"a{r['id']}"
        r["similar_to"] = " ".join(sorted(groups.get(key, []), key=lambda s: (s[0] == "a", s)))
    new = [r for r in rows if r["set"] == "new"]
    assign(new, args.labellers, args.double)
    for k, r in enumerate(sorted((r for r in rows if r["set"] == "recheck"), key=lambda r: r["id"])):
        r["double_label"], r["labeller"] = "no", args.labellers[k % len(args.labellers)]

    with (out / "assignment.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["id", "set", "repo", "notebook", "path", "page", "labeller",
                                           "double_label", "similar_to", "library", "platform"])  # fmt: skip
        w.writeheader()
        w.writerows(rows)
    for name in args.labellers:
        mine = [dict(r, labeller=name) for r in rows if r["labeller"] in (name, "all")]
        write_sheet(out / f"labels_{name}.xlsx", mine)
        print(f"{name}: {len(mine)} notebooks")
    if args.second:
        theirs = [dict(r, labeller=args.second) for r in rows if r["labeller"] == "all"]
        write_sheet(out / f"labels_{args.second}.xlsx", theirs)
        print(f"{args.second}: {len(theirs)} notebooks (double-labelled only)")

    trs = "\n".join(
        f"<tr><td>{r['id']}</td><td>{r['set']}</td><td><a href='{r['page']}'>{html.escape(r['notebook'])}</a></td>"
        f"<td>{html.escape(r['repo'])}</td><td>{html.escape(r['library'] or '')}</td>"
        f"<td>{html.escape(r['labeller'])}</td><td>{'<span class=tag>both</span>' if r['double_label'] == 'yes' else ''}</td>"
        f"<td>{html.escape(r['similar_to'])}</td></tr>" for r in rows)  # fmt: skip
    (out / "index.html").write_text(
        f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
        f"initial-scale=1'><title>Notebook labelling</title><style>{CSS}</style>"
        f"<h1>Real-notebook labelling: {len(new)} new notebooks and {len(rows) - len(new)} "
        f"to re-label</h1><div class='meta'>Read "
        f"<a href='guide.html'>the labelling guide</a> first. Label in your "
        f"own <code>labels_&lt;name&gt;.xlsx</code>; 'both' rows are labelled by everyone, "
        f"independently. 'similar' lists notebooks with largely the same code (aN = audited "
        f"notebook N).</div><table><tr><th>id</th><th>set</th><th>notebook</th><th>repo</th><th>library</th>"
        f"<th>labeller</th><th>both</th><th>similar</th></tr>{trs}</table>",
        encoding="utf-8")  # fmt: skip
    import markdown

    guide = (ROOT / "data" / "real" / "labelling_guide.md").read_text(encoding="utf-8")
    (out / "guide.html").write_text(
        f"<!doctype html><meta charset='utf-8'><meta name='viewport' content='width=device-width,"
        f"initial-scale=1'><title>Labelling guide</title><style>{CSS}</style>"
        f"<p><a href='index.html'>&larr; all notebooks</a></p>"
        + markdown.markdown(guide, extensions=["tables"]), encoding="utf-8")  # fmt: skip
    n_sim = sum(bool(r["similar_to"]) for r in new)
    print(f"{len(new)} new + {len(rows) - len(new)} recheck notebooks -> {out}; "
          f"{n_sim} new ones have a similar notebook")


if __name__ == "__main__":
    main()
