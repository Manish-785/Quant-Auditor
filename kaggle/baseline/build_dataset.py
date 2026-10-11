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
  (both items of each pair) from ``data/auditor/gen-v1``;
* ``notebooks/``: real development notebooks (never the audited ones) for a code-only
  reading test, listed in ``notebooks.txt``: the ones that run in our sandbox plus up to
  ``--others-per-library`` per library from the rest;
* ``requirements-tools.txt``: the library versions the items were generated with (so the
  code prints what it printed when the labels were made);
* ``dataset-metadata.json`` for ``kaggle datasets create`` (set your user name with
  ``--kaggle-user``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

NAME = "qa-auditor-baseline"
CODE = ("auditor", "scripts", "schemas", "pyproject.toml")
DATA = ("data/fees", "data/costs", "data/cache/prices", "data/cache/spreads",
        "data/cache/notebook_data")  # fmt: skip
SKIP_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".env", ".git"}
SKIP_DATA = {"FB.csv"}  # served as META (auditor.sandbox.datashim.RENAMED); the file is wrong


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


def test_items(gen: Path) -> list[str]:
    from auditor.env.cases import read_items
    from auditor.sft.splits import split_of

    return [json.dumps(it) for it in read_items(gen) if split_of(it) == "test"]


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
    ap.add_argument("--gen", default="data/auditor/gen-v1/items.jsonl.gz")
    ap.add_argument("--others-per-library", type=int, default=2)
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--out", default="kaggle/baseline/build")
    args = ap.parse_args()

    out = ROOT / args.out / NAME
    if out.exists():
        shutil.rmtree(out)
    repo = out / "repo"
    n = sum(_copy(ROOT / p, repo / p) for p in CODE + DATA)
    items = test_items(ROOT / args.gen)
    dst = repo / "data" / "auditor" / "baseline" / "test_items.jsonl.gz"
    dst.parent.mkdir(parents=True, exist_ok=True)
    import gzip

    with gzip.open(dst, "wt", encoding="utf-8") as fh:
        fh.write("\n".join(items) + "\n")
    print(f"{n} code and data files, {len(items)} test items")

    listed = []
    if args.repos:
        for rel in pick_notebooks(ROOT / "report" / "tables" / "notebook_feasibility.csv",
                                  args.others_per_library):  # fmt: skip
            src = Path(args.repos) / rel
            if src.exists():
                _copy(src, out / "notebooks" / rel)
                listed.append(f"notebooks/{rel}")
        print(f"{len(listed)} development notebooks")
    else:
        print("no --repos: no real notebooks in the dataset")
    (out / "notebooks.txt").write_text("".join(f"{p}\n" for p in listed), encoding="utf-8")

    libs = json.loads((ROOT / args.gen).with_name("summary.json").read_text())["libraries"]
    (out / "requirements-tools.txt").write_text(
        f"numpy=={libs['numpy']}\npandas=={libs['pandas']}\n"
        f"scikit-learn=={libs['scikit-learn']}\nscipy\npyarrow\nyfinance\n"
        f"# python {libs['python']} (the items were generated with it)\n",
        encoding="utf-8",
    )
    meta = {"title": "QA auditor baseline", "id": f"{args.kaggle_user}/{NAME}",
            "licenses": [{"name": "other"}]}  # fmt: skip
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")

    bad = [p for p in out.rglob("*") if p.name.startswith(".env") or p.name == "kaggle.json"]
    if bad:
        raise SystemExit(f"refusing to build: secrets in the bundle {bad}")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out).as_posix())
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
