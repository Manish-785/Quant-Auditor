"""Pack the multi-turn SFT data as the private Kaggle Dataset ``qa-auditor-traj-data``.

    python kaggle/sft/build_dataset.py [--traj data/auditor/traj-v5] [--kaggle-user <you>]

Writes ``kaggle/sft/build/qa-auditor-traj-data/`` (gitignored) and a zip of it to upload
(kaggle.com -> Datasets -> New Dataset, private; Kaggle unzips it). Contents:

* ``train.jsonl``, ``val.jsonl``: teacher trajectories (one episode per line: ``id``,
  ``messages`` in the OpenAI / Qwen tool-calling format, ``meta``; never train on ``meta``);
* ``tools.json``: the tool specs, passed to the chat template as ``tools=``;
* ``card.json``: counts, source, system prompt;
* ``multiturn.py``: ``auditor/sft/multiturn.py`` (token ids with an assistant-only loss mask;
  imports nothing else from the repository, so ``sys.path.append`` the dataset folder and
  ``from multiturn import load_split, tokenize_split``);
* ``README.md``: the format and how to use it (``kaggle/sft/README.md``).
"""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = "qa-auditor-traj-data"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traj", default="data/auditor/traj-v5")
    ap.add_argument("--kaggle-user", default="YOUR_KAGGLE_USERNAME")
    ap.add_argument("--out", default="kaggle/sft/build")
    args = ap.parse_args()

    src = ROOT / args.traj
    out = ROOT / args.out / NAME
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in ("train.jsonl", "val.jsonl", "tools.json", "card.json"):
        if not (src / f).exists():
            raise SystemExit(f"missing {src / f}: build the trajectories first")
        shutil.copy2(src / f, out / f)
    shutil.copy2(ROOT / "auditor" / "sft" / "multiturn.py", out / "multiturn.py")
    shutil.copy2(Path(__file__).with_name("README.md"), out / "README.md")
    meta = {"title": "QA auditor trajectories", "id": f"{args.kaggle_user}/{NAME}",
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
    n = {s: sum(1 for _ in (out / f"{s}.jsonl").open()) for s in ("train", "val")}
    print(f"wrote {zpath} ({zpath.stat().st_size / 1e6:.1f} MB): {n}")


if __name__ == "__main__":
    main()
