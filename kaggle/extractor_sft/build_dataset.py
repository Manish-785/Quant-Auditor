"""Pack the extractor data and the code the notebooks need as the private Kaggle Dataset ``qa-extractor-data``.

    python kaggle/extractor_sft/build_dataset.py [--data data/extractor] [--kaggle-user <you>]

Writes ``kaggle/extractor_sft/build/qa-extractor-data/`` (``kaggle/*/build`` is not committed) and a zip of it to
upload (kaggle.com -> Datasets -> New Dataset, private; share it with the other account). Contents:

* ``{train,val,test_main,test_known_company}_final.jsonl``: the built examples (never train on ``meta``);
* ``pipeline_final.jsonl`` when built: every 10-K of the 50 validation and test companies, for the pipeline
  experiment (run ``kaggle/extractor_eval/eval.ipynb`` with ``SPLITS = ["pipeline"]``; never train on it);
* ``companies.csv``, ``build_stats.json``: the company split and the build summary;
* ``card.json``: counts, build version, the checker's verdict (``check_report.json`` when present);
* code, importable after ``sys.path.append(<dataset folder>)``: ``sft_data.py`` (chat messages, loss mask),
  ``extractor_eval.py`` + ``common.py`` + ``filings.py`` (scorer and reward), ``check_extractor_data.py``;
* ``extractor_v3.json`` (output schema for constrained decoding) and ``README.md``.
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "qa-extractor-data"
SPLITS = ["train", "val", "test_main", "test_known_company"]
CODE = {"sft_data.py": "extractor/sft_data.py", "extractor_eval.py": "extractor/extractor_eval.py",
        "common.py": "extractor/common.py", "filings.py": "extractor/filings.py",
        "check_extractor_data.py": "scripts/check_extractor_data.py", "extractor_v3.json": "schemas/extractor_v3.json",
        "README.md": "kaggle/extractor_sft/README.md"}


def build(data: Path, out_root: Path, kaggle_user: str) -> Path:
    out = out_root / NAME
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts = {}
    for s in SPLITS:
        src = data / f"{s}_final.jsonl"
        if not src.exists():
            raise SystemExit(f"missing {src}: run filter_mixed.py and finalize_extractor_data.py first")
        shutil.copy2(src, out / src.name)
        counts[s] = sum(1 for line in src.open(encoding="utf-8") if line.strip())
    pipe = data / "pipeline_final.jsonl"                 # the pipeline extraction set (extractor/build_pipeline_set.py)
    if pipe.exists():
        shutil.copy2(pipe, out / pipe.name)
        counts["pipeline"] = sum(1 for line in pipe.open(encoding="utf-8") if line.strip())
    for f in ("companies.csv", "build_stats.json"):
        if not (data / f).exists():
            raise SystemExit(f"missing {data / f}")
        shutil.copy2(data / f, out / f)
    for name, rel in CODE.items():
        shutil.copy2(ROOT / rel, out / name)
    stats = json.loads((data / "build_stats.json").read_text())
    card = {"name": NAME, "examples": counts, "build_version": stats.get("build_version"),
            "format": "one example per line: id, task, prompt, target {facts}, meta (split, group = CIK, fy, kind, filing)"}
    report = data / "check_report.json"
    if report.exists():
        rows = json.loads(report.read_text())
        card["check"] = {s: sum(r["status"] == s for r in rows) for s in ("PASS", "FAIL", "WARN", "INFO", "SKIP")}
        card["check_failures"] = [r["check"] for r in rows if r["status"] == "FAIL"]
    (out / "card.json").write_text(json.dumps(card, indent=1) + "\n")
    meta = {"title": "QA extractor data", "id": f"{kaggle_user}/{NAME}", "licenses": [{"name": "other"}]}
    (out / "dataset-metadata.json").write_text(json.dumps(meta, indent=1) + "\n")
    bad = [p for p in out.rglob("*") if p.name.startswith(".env") or p.name == "kaggle.json"]
    if bad:
        raise SystemExit(f"refusing to build: secrets in the bundle {bad}")
    zpath = out.with_suffix(".zip")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(out).as_posix())
    return zpath


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/extractor")
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--out", default="kaggle/extractor_sft/build")
    a = ap.parse_args()
    z = build(ROOT / a.data, ROOT / a.out, a.kaggle_user)
    card = json.loads((z.with_suffix("") / "card.json").read_text())
    print(json.dumps(card, indent=1))
    if card.get("check_failures"):
        print("WARNING: the checker reported failures:", card["check_failures"])
    print(f"upload {z} ({z.stat().st_size / 2**20:.1f} MiB) as the private Kaggle Dataset {NAME}")


if __name__ == "__main__":
    main()
