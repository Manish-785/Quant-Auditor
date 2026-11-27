"""Pack the auditor bundle for the cluster (run LOCALLY, from the repository root).

    python training/cluster/pack_bundle.py

Evaluation and GRPO run the auditor in its environment: the tools execute the backtest code on
our price data. They need the same bundle as the Kaggle notebooks (``qa-auditor-baseline``):
the code (``auditor/``, ``scripts/``, ``schemas/``), the price, spread and notebook-data
caches, the test / train items, the real notebooks and ``requirements-tools.txt``. This script

1. rebuilds it with ``kaggle/baseline/build_dataset.py`` (so it carries the current code and
   items);
2. carries the **real notebooks** over from the previous Kaggle bundle
   (``kaggle/baseline/build/qa-auditor-baseline.zip``, the one uploaded to Kaggle): the 29
   audited (``audited/``), the 92 new (``real2/``) and the development ones (``notebooks/``),
   with their lists. A rebuild cannot make them here: ``real2/`` is not made by
   ``build_dataset.py`` at all, and the other two need ``--repos`` (git clones of the
   notebooks' GitHub repositories, which are not on this machine). The previous zip is kept as
   ``training/cluster/kaggle-bundle-prev.zip`` before the rebuild overwrites it;
3. adds under ``repo/data/``: the fundamentals table and its companies' prices (on Kaggle a
   separate dataset, ``qa-auditor-fundamentals``), the v7 negatives
   (``data/auditor/neg-v1/items.jsonl``) and the real-notebook labels (``audited_v2.csv``,
   ``audited29_recheck.csv``);
4. writes ``training/cluster/bundle/`` and ``training/cluster/bundle.zip`` (to upload).

``--repos CLONES`` passes the clones to ``build_dataset.py`` (then ``audited/`` and
``notebooks/`` come from them; ``real2/`` still from the previous zip). ``--skip-build`` uses
the previous Kaggle bundle as it is (old code).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BUILT = ROOT / "kaggle" / "baseline" / "build" / "qa-auditor-baseline"
PREV = HERE / "kaggle-bundle-prev.zip"
# the real notebooks and their lists, taken from the previous bundle when the build lacks them
NOTEBOOK_SETS = {"audited": "audited.txt", "real2": "real2.txt", "notebooks": "notebooks.txt"}
# added to the bundle's repo/ (v7_negatives_plan.md): the fundamentals (a separate dataset on
# Kaggle), the v7 negatives (their val split is a held-out false-alarm check) and the labels of
# the 29 + 92 real notebooks (scored on the cluster by v7_report.py)
EXTRA = ("data/fundamentals/fundamentals_xbrl.csv.gz", "data/cache/prices/fundamentals-v1.parquet",
         "data/auditor/neg-v1/items.jsonl", "data/real/audited_v2.csv",
         "data/real/audited29_recheck.csv")  # fmt: skip


def _listed(root: Path, txt: str) -> int:
    p = root / txt
    return sum(1 for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()) if p.exists() else 0


def carry_notebooks(out: Path, prev: Path) -> None:
    """Copy each notebook set the fresh build lacks (empty or missing list) from ``prev``."""
    with zipfile.ZipFile(prev) as zf:
        names = zf.namelist()
        for folder, txt in NOTEBOOK_SETS.items():
            if _listed(out, txt):
                print(f"{folder}: {_listed(out, txt)} notebooks from the build")
                continue
            if txt not in names:
                print(f"{folder}: not in the previous bundle either (its runs will be skipped)")
                continue
            if (out / folder).exists():
                shutil.rmtree(out / folder)
            members = [n for n in names if n.startswith(f"{folder}/") or n == txt]
            zf.extractall(out, members)
            print(f"{folder}: {_listed(out, txt)} notebooks carried over from {prev.name}")
        if "notebooks.json" in names:  # original paths of the renamed notebooks
            import json

            old = json.loads(zf.read("notebooks.json"))
            cur = out / "notebooks.json"
            new = json.loads(cur.read_text(encoding="utf-8")) if cur.exists() else {}
            cur.write_text(json.dumps({**old, **new}, indent=1) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repos", default=None,
                    help="git clones of the notebooks' repositories (optional; see above)")
    ap.add_argument("--skip-build", action="store_true",
                    help="use the previous Kaggle bundle as it is (old code)")  # fmt: skip
    ap.add_argument("--no-zip", action="store_true")
    args = ap.parse_args()

    kaggle_zip = BUILT.with_suffix(".zip")
    if not PREV.exists():
        if not kaggle_zip.exists():
            raise SystemExit(f"no previous bundle {kaggle_zip}: the real notebooks come from it")
        shutil.copy2(kaggle_zip, PREV)  # before the rebuild overwrites it
        print(f"kept the previous Kaggle bundle as {PREV}")

    if args.skip_build:
        if BUILT.exists():
            shutil.rmtree(BUILT)
        shutil.unpack_archive(PREV, BUILT)
    else:
        cmd = [sys.executable, "kaggle/baseline/build_dataset.py"]
        if args.repos:
            cmd += ["--repos", args.repos]
        print(">", " ".join(cmd), flush=True)
        subprocess.run(cmd, cwd=ROOT, check=True)
    if not (BUILT / "repo" / "scripts" / "run_agent.py").exists():
        raise SystemExit(f"no bundle at {BUILT}")

    out = HERE / "bundle"
    if out.exists():
        shutil.rmtree(out)
    shutil.copytree(BUILT, out)
    carry_notebooks(out, PREV)
    for rel in EXTRA:
        src = ROOT / rel
        if src.exists():
            (out / "repo" / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / "repo" / rel)
            print("added", rel)
        else:
            print("missing (the runs that need it are skipped):", rel)
    n = sum(1 for p in out.rglob("*") if p.is_file())
    print(f"{out}: {n} files")
    if not args.no_zip:
        z = shutil.make_archive(str(HERE / "bundle"), "zip", out)
        print(f"wrote {z} ({Path(z).stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
