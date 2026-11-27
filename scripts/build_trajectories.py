"""Teacher trajectories for multi-turn SFT (the design notes section 6.5).

    python scripts/build_trajectories.py --out data/auditor/traj-v6 --pairs-per-cell 8 \
        --val-pairs-per-cell 1 --workers 2   # items: gen-v2, fund-v1, fund-v2

v6: ``--cell-pairs`` takes more pairs from named cells (default: 40 train / 3 val
PUBLICATION_LAG and 20 / 2 look-ahead pairs on the training fundamental template).

Splits pairs as the single-step data (``auditor.sft.splits``: by template, val by pair hash),
takes up to ``--pairs-per-cell`` pairs per (template, injected flaws) cell from train and
``--val-pairs-per-cell`` from val, and runs the scripted teacher (``auditor.env.teacher``)
on both items of each pair with the real tools. ``--code-only-share`` of the pairs are
treated as not runnable (no first run, tools unavailable, the teacher answers from the
code), as most real notebooks are.

Writes ``train.jsonl`` / ``val.jsonl`` (one episode per line: ``id``, ``messages`` in the
OpenAI / Qwen tool-calling format, ``meta``), ``tools.json`` (the tool specs to pass to the
chat template) and ``card.json``. The test split is not turned into trajectories: the model
is evaluated by running it in the environment (``scripts/run_agent.py``) on the ``sft-v2``
test items. Resumable: finished episodes are skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.env.cases import read_items  # noqa: E402
from auditor.env.env import SYSTEM_PROMPT, TOOL_SPECS  # noqa: E402
from auditor.sft.splits import split_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def episode(item: dict, partner: dict, runnable: bool) -> dict:
    from auditor.env import score as es
    from auditor.env.cases import item_case
    from auditor.env.teacher import trajectory

    t0 = time.time()
    try:
        tr = trajectory(item, partner, runnable=runnable)
    except Exception as e:  # noqa: BLE001 - one failing episode must not stop the build
        return {"id": item["id"], "error": f"{type(e).__name__}: {e}"[:500]}
    s = es.score_episode(tr["answer"], es.labels(item), tr["calls"], tr["printed"],
                         item_case(item).code, runnable)  # fmt: skip
    return {
        "id": item["id"],
        "messages": tr["messages"],
        "meta": {
            "split": split_of(item),
            "template": item["template"],
            "role": item["role"],
            "pair_bug_type": "+".join(item["injected"]),
            "n_calls": len(tr["calls"]),
            "runnable": runnable,
            "grounded": s["grounded"],
            "seconds": round(time.time() - t0, 1),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+",
                    default=["data/auditor/gen-v2/items.jsonl.gz",
                             "data/auditor/fund-v1/items.jsonl.gz",
                             "data/auditor/fund-v2/items.jsonl.gz"])  # fmt: skip
    ap.add_argument("--out", default="data/auditor/traj-v6")
    ap.add_argument("--pairs-per-cell", type=int, default=8, help="train cells")
    ap.add_argument("--val-pairs-per-cell", type=int, default=1, help="val cells (val has as "
                    "many cells as train but should be ~10%% of the data)")  # fmt: skip
    ap.add_argument("--cell-pairs", nargs="*", default=[
        "quality_roe:PUBLICATION_LAG=40/3", "quality_roe:LOOKAHEAD_SHIFT=20/2"],
        help="TEMPLATE:FLAWS=TRAIN[/VAL] pairs for these cells instead of the per-cell numbers "
             "(v6: the pipeline flaw and the fundamental look-ahead, weak in the v5 model)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument(
        "--code-only-share",
        type=float,
        default=0.4,
        help="pairs whose code is treated as not runnable (as most real notebooks)",
    )
    args = ap.parse_args()
    items = [it for path in args.items for it in read_items(ROOT / path)]
    pairs: dict[str, dict] = defaultdict(dict)
    for it in items:
        pairs[it["pair_id"]][it["role"]] = it
    cells: dict[tuple, list[str]] = defaultdict(list)
    for pid, p in pairs.items():
        split = split_of(p["flawed"])
        if split in ("train", "val"):
            cells[(split, p["flawed"]["template"], "+".join(p["flawed"]["injected"]))].append(pid)
    per_cell = {"train": args.pairs_per_cell, "val": args.val_pairs_per_cell}
    override: dict[tuple, int] = {}
    for spec in args.cell_pairs or []:
        cell, n = spec.split("=")
        template, flaws = cell.split(":")
        n_train, _, n_val = n.partition("/")
        override[("train", template, flaws)] = int(n_train)
        override[("val", template, flaws)] = int(n_val or per_cell["val"])
    chosen = [pid for key in sorted(cells) for pid in sorted(cells[key],
              key=lambda s: zlib.crc32(s.encode()))[: override.get(key, per_cell[key[0]])]]  # fmt: skip
    keep = {pairs[pid][role]["id"] for pid in chosen for role in ("flawed", "control")}
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    done = set()
    for split in ("train", "val"):
        path = out / f"{split}.jsonl"
        if path.exists():
            done |= {json.loads(ln)["id"] for ln in path.read_text().splitlines() if ln.strip()}

    def runnable(pid: str) -> bool:  # both items of a pair alike, stable across runs
        return zlib.crc32(("run:" + pid).encode()) % 1000 >= 1000 * args.code_only_share

    jobs = [(p[role], p["control" if role == "flawed" else "flawed"], runnable(pid))
            for pid in chosen for p in [pairs[pid]] for role in ("flawed", "control")
            if p[role]["id"] not in done]  # fmt: skip
    print(f"{len(chosen)} pairs chosen, {len(jobs)} episodes to run")
    t0 = time.time()
    with ProcessPoolExecutor(args.workers) as ex:
        futures = {ex.submit(episode, *job): job[0]["id"] for job in jobs}
        for k, fut in enumerate(as_completed(futures), 1):
            ep = fut.result()
            name = "failed" if "error" in ep else ep["meta"]["split"]
            with (out / f"{name}.jsonl").open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(ep) + "\n")
            if "error" in ep:
                print(f"failed {ep['id']}: {ep['error'][:200]}")
            if k % 20 == 0 or k == len(jobs):
                print(f"[{k}/{len(jobs)}] {time.time() - t0:.0f}s")
    for split in ("train", "val"):  # episodes of an earlier, larger choice are dropped
        path = out / f"{split}.jsonl"
        if path.exists():
            lines = [ln for ln in path.read_text().splitlines()
                     if ln.strip() and json.loads(ln)["id"] in keep]  # fmt: skip
            path.write_text("".join(ln + "\n" for ln in lines))
    (out / "tools.json").write_text(json.dumps(TOOL_SPECS, indent=1) + "\n")
    stats: dict[str, Counter] = {}
    for split in ("train", "val"):
        path = out / f"{split}.jsonl"
        lines = path.read_text().splitlines() if path.exists() else []
        eps = [json.loads(ln) for ln in lines if ln.strip()]
        stats[split] = Counter(f"{e['meta']['pair_bug_type']}:{e['meta']['role']}" for e in eps)
        stats[split]["ungrounded"] = sum(not e["meta"].get("grounded", True) for e in eps)
        stats[split]["calls_total"] = sum(e["meta"]["n_calls"] for e in eps)
        stats[split]["code_only_episodes"] = sum(not e["meta"]["runnable"] for e in eps)
    card = {"dataset": "qa-auditor-traj-data", "system_prompt": SYSTEM_PROMPT,
            "pairs_per_cell": per_cell, "cell_pairs": args.cell_pairs or [], "source": args.items,
            "counts": {k: dict(sorted(v.items())) for k, v in stats.items()}}  # fmt: skip
    (out / "card.json").write_text(json.dumps(card, indent=1) + "\n")
    print(json.dumps(card["counts"], indent=1))


if __name__ == "__main__":
    main()
