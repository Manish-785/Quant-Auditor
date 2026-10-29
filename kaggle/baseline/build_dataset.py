"""Build the Kaggle Dataset for the prompted multi-turn baseline (kaggle/baseline/README.md).

    python kaggle/baseline/build_dataset.py --repos <dir with the cloned notebook repos>

Writes ``kaggle/baseline/build/qa-auditor-baseline/`` (gitignored) and a zip of it next to
it, to upload as a private Kaggle Dataset. It holds only what the run needs, picked by an
explicit list (never ``.env``, other secrets or the 30 audited notebooks):

* ``repo/``: the code (``auditor/``, ``scripts/``, ``schemas/``, ``pyproject.toml``) and the
  data the tools read: prices (``data/cache/prices``), 1-minute spread estimates
  (``data/cache/spreads``), fetched notebook data (``data/cache/notebook_data``), the fee
  table and spread calibration;
* ``repo/data/auditor/baseline/test_items.jsonl.gz``: every item of the test templates
  (both items of each pair) from ``data/auditor/gen-v2``; ``test_items_fund.jsonl.gz``: the
  held-out fundamental template's pairs from ``data/auditor/fund-v1`` (with the fundamentals
  table and its companies' prices); and ``train_items.jsonl.gz``: the
  train split without stored diagnostics, for GRPO rollouts (``kaggle/grpo/grpo.ipynb``);
* ``notebooks/``: real development notebooks (never the audited ones) for a code-only
  reading test, listed in ``notebooks.txt``: the ones that run in our sandbox plus up to
  ``--others-per-library`` per library from the rest;
* ``audited/``: the 30 hand-audited notebooks (evaluation only, never training), listed in
  ``audited.txt``; their labels are ``repo/data/real/audited30.csv`` and
  ``scripts/score_real_audit.py`` scores a run on them;
* ``requirements-tools.txt``: the library versions the items were generated with (so the
  code prints what it printed when the labels were made);
* ``dataset-metadata.json`` for ``kaggle datasets create`` (set your user name with
  ``--kaggle-user``).
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NAME = "qa-auditor-baseline"
CODE = ("auditor", "scripts", "schemas", "pyproject.toml")
DATA = ("data/fees", "data/costs", "data/cache/prices", "data/cache/spreads",
        "data/cache/notebook_data", "data/real")  # fmt: skip
# the fundamentals table and its companies' prices (~45 MB) are a separate Kaggle Dataset,
# qa-auditor-fundamentals (the two files as they are in data/): the notebooks copy them in
# everything the tools import (pyproject's base and auditor dependencies), at versions the
# test suite passed with; numpy, pandas and scikit-learn are taken from the generation run
TOOL_PINS = {
    "numpy": None, "pandas": None, "scikit-learn": None, "scipy": "1.18.1",
    "pyyaml": "6.0.3", "pydantic": "2.13.5", "jsonschema": "4.26.0", "yfinance": "1.7.0",
    "bidask": "2.1.0", "exchange_calendars": "4.13.2", "pyarrow": "25.0.1",
    "backtesting": "0.6.6", "bokeh": "3.10.1",  # library-style templates
}  # fmt: skip
SKIP_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".env", ".git"}
SKIP_DATA = {"FB.csv", "fundamentals-v1.parquet", "fundamentals-v1.json"}  # served as META (auditor.sandbox.datashim.RENAMED); the file is wrong
# Kaggle refuses some characters in dataset file names (e.g. "&"): notebook paths are
# rewritten to letters, digits, ".", "_", "-" (the original paths are in notebooks.json)
SAFE = re.compile(r"[^A-Za-z0-9._-]")


def safe_path(rel: str) -> str:
    return "/".join(SAFE.sub("_", part) for part in rel.split("/"))


def _copy(src: Path, dst: Path) -> int:
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        return 1
    n = 0
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if p.is_dir() or SKIP_NAMES & set(rel.parts) or p.name in SKIP_DATA:
            continue
        if p.name.startswith(".env") or p.suffix == ".pyc":
            continue
        n += _copy(p, dst / rel)
    return n


def _copy_without_outputs(src: Path, dst: Path) -> None:
    """A notebook with its saved outputs (often large images) removed: the auditor reads the
    code cells only."""
    nb = json.loads(src.read_text(encoding="utf-8"))
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"], cell["execution_count"] = [], None
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(nb, indent=1), encoding="utf-8")


def _items(gens: list[Path]) -> list[dict]:
    from auditor.env.cases import read_items

    return [it for g in gens for it in read_items(g)]


def test_items(gens: list[Path]) -> list[str]:
    from auditor.sft.splits import split_of

    return [json.dumps(it) for it in _items(gens) if split_of(it) == "test"]


def train_items(gens: list[Path]) -> list[str]:
    """Train-split items for GRPO rollouts, without their stored diagnostics (the rollouts
    run the tools themselves; labels, code parameters and metrics are kept)."""
    from auditor.sft.splits import split_of

    return [json.dumps({k: v for k, v in it.items() if k != "diagnostics"})
            for it in _items(gens) if split_of(it) == "train"]  # fmt: skip


def pick_notebooks(report: Path, others_per_library: int) -> list[str]:
    import pandas as pd

    sys.path.insert(0, str(ROOT / "scripts"))
    from notebook_feasibility import AUDITED_PATHS

    df = pd.read_csv(report)
    df = df[~df.path.apply(lambda p: any(a in p for a in AUDITED_PATHS))]
    runs = df[df.outcome == "runs"].path.tolist()
    rest = df[(df.outcome != "runs") & (df.outcome != "Python 2 code")]
    others = (rest.sort_values("path").groupby("library").head(others_per_library).path.tolist()
              if "library" in rest else [])  # fmt: skip
    return runs + [p for p in others if p not in runs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default=None, help="the cloned notebook repositories")
    ap.add_argument("--gen", default="data/auditor/gen-v2/items.jsonl.gz")
    ap.add_argument("--fund", nargs="+", default=["data/auditor/fund-v1/items.jsonl.gz",
                                                  "data/auditor/fund-v2/items.jsonl.gz"],
                    help="the pipeline's fundamental pairs (a separate test file, so the main "
                         "test sample stays the one earlier runs used; fund-v2: v6 training "
                         "pairs only)")  # fmt: skip
    ap.add_argument("--others-per-library", type=int, default=2)
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--out", default="kaggle/baseline/build")
    args = ap.parse_args()

    out = ROOT / args.out / NAME
    if out.exists():
        shutil.rmtree(out)
    repo = out / "repo"
    n = sum(_copy(ROOT / p, repo / p) for p in CODE + DATA)
    gens = [ROOT / args.gen] + [ROOT / f for f in args.fund if (ROOT / f).exists()]
    items = test_items(gens[:1])
    dst = repo / "data" / "auditor" / "baseline" / "test_items.jsonl.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    import gzip

    with gzip.open(dst, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(items) + "\n")
    train = train_items(gens)
    with gzip.open(dst.with_name("train_items.jsonl.gz"), "wt", encoding="utf-8") as fh:
        fh.write("\n".join(train) + "\n")
    fund = test_items(gens[1:]) if len(gens) > 1 else []
    if fund:
        with gzip.open(dst.with_name("test_items_fund.jsonl.gz"), "wt", encoding="utf-8") as fh:
            fh.write("\n".join(fund) + "\n")
    print(f"{n} code and data files, {len(items)} test items (+{len(fund)} fundamental), "
          f"{len(train)} train items (GRPO)")  # fmt: skip

    listed, original = [], {}
    if args.repos:
        for rel in pick_notebooks(ROOT / "report" / "tables" / "notebook_feasibility.csv",
                                  args.others_per_library):  # fmt: skip
            src = Path(args.repos) / rel
            if src.exists():
                name = f"notebooks/{safe_path(rel)}"
                if name in original:
                    raise SystemExit(f"two notebooks map to {name}")
                _copy(src, out / name)
                listed.append(name)
                original[name] = rel
        print(f"{len(listed)} development notebooks")
        import csv

        audited = []
        with (ROOT / "data" / "real" / "audited30.csv").open(encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                src = Path(args.repos) / row["path"]
                if row["in_eval"] == "True" and src.exists():
                    name = f"audited/{safe_path(row['path'])}"
                    _copy_without_outputs(src, out / name)
                    audited.append(name)
                    original[name] = row["path"]
        (out / "audited.txt").write_text("".join(f"{p}\n" for p in audited), encoding="utf-8")
        print(f"{len(audited)} hand-audited notebooks (evaluation only)")
    else:
        print("no --repos: no real notebooks in the dataset")
    (out / "notebooks.txt").write_text("".join(f"{p}\n" for p in listed), encoding="utf-8")
    (out / "notebooks.json").write_text(json.dumps(original, indent=1) + "\n", encoding="utf-8")

    libs = json.loads(gens[0].with_name("summary.json").read_text())["libraries"]
    pins = {**TOOL_PINS, "numpy": libs["numpy"], "pandas": libs["pandas"],
            "scikit-learn": libs["scikit-learn"]}  # fmt: skip
    (out / "requirements-tools.txt").write_text(
        "".join(f"{k}=={v}\n" for k, v in pins.items())
        + f"# python {libs['python']} (the items were generated with it)\n",
        encoding="utf-8",
    )
    meta = {"title": "QA auditor baseline", "id": f"{args.kaggle_user}/{NAME}",
            "licenses": [{"name": "other"}]}  # fmt: skip
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")

    bad = [p for p in out.rglob("*") if p.name.startswith(".env") or p.name == "kaggle.json"]
    if bad:
        raise SystemExit(f"refusing to build: secrets in the bundle {bad}")
    odd = [p for p in out.rglob("*") if SAFE.search(p.name)]
    if odd:
        raise SystemExit(f"file names Kaggle may refuse: {[str(p) for p in odd[:5]]}")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out).as_posix())
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
