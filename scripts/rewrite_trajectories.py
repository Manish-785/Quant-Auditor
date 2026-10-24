"""Rewrite teacher trajectories with the current teacher's text, from their recorded tools.

    python scripts/rewrite_trajectories.py --src data/auditor/traj-v3 --out data/auditor/traj-v4

The v4 teacher (``auditor.env.teacher``) makes the same tool calls with the same arguments
as v3; only the auditor's text changes (the place-by-place verdict, ``checklist``). So
traj-v4 was built from traj-v3's recorded observations instead of re-running every tool
(the cloud build was killed twice by restarts): 322 episodes re-run from scratch with
``scripts/build_trajectories.py`` were identical to their rewrite. Writes ``train.jsonl`` /
``val.jsonl`` and copies ``tools.json``; run ``build_trajectories.py --out <out>`` after
it (nothing left to run) to write ``card.json``.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from auditor.env.cases import read_items  # noqa: E402
from auditor.env.reading import reading_notes  # noqa: E402
from auditor.env.teacher import FIX, SUSPICION, checklist  # noqa: E402


def _obs(m: dict) -> dict:
    c = m["content"]
    return json.loads(c) if isinstance(c, str) else c


def rewrite(ep: dict, item: dict) -> dict:
    ms = json.loads(json.dumps(ep["messages"]))
    a = [i for i, m in enumerate(ms) if m["role"] == "assistant"]
    if not ep["meta"]["runnable"]:
        notes = " ".join(reading_notes(item))
        ms[a[-1]]["content"] = (f"The code cannot be run here, so I audit it by reading. "
                                f"{notes}\n{checklist(item)}")  # fmt: skip
        return {**ep, "messages": ms}
    verdict = checklist(item, _obs(ms[a[0] + 1]), _obs(ms[a[1] + 1]))
    patches = a[2:-1]
    for j, i in enumerate(patches):
        if ms[i]["tool_calls"][0]["function"]["name"] != "patch_and_run":
            raise ValueError(f"{ep['id']}: unexpected call order")
        old = ms[i]["content"]
        line = int(old.split()[1])  # "Line N <suspicion>. ..."
        flaw = next(f["flaw_type"] for f in item["findings"] if f["line"] == line
                    and old.startswith(f"Line {line} {SUSPICION[f['flaw_type']]}."))  # fmt: skip
        body = f"Line {line} {SUSPICION[flaw]}. {FIX[flaw].capitalize()} and compare."
        ms[i]["content"] = (f"{verdict}\n" if j == 0 else "") + body
    ms[a[-1]]["content"] = "Measured; submitting." if patches else f"{verdict}\nSubmitting."
    return {**ep, "messages": ms}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/auditor/traj-v3")
    ap.add_argument("--out", default="data/auditor/traj-v4")
    ap.add_argument("--items", default="data/auditor/gen-v2/items.jsonl.gz")
    args = ap.parse_args()
    items = {it["id"]: it for it in read_items(ROOT / args.items)}
    src, out = ROOT / args.src, ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        lines = (src / f"{split}.jsonl").read_text().splitlines()
        eps = [rewrite(json.loads(ln), items[json.loads(ln)["id"]]) for ln in lines if ln.strip()]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
        print(split, len(eps))
    shutil.copy(src / "tools.json", out / "tools.json")


if __name__ == "__main__":
    main()
