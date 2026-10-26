"""GRPO rollouts: sample episodes from the current policy on training pairs and score them.

    python scripts/grpo_rollouts.py --step 3 --model auditor-3 --out runs/grpo/step-3.jsonl \
        [--source data/auditor/gen-v2/items.jsonl.gz] [--pairs 4] [--group 4] \
        [--temperature 1.0] [--workers 4] [--code-only-share 0.4] [--call-cost 0.05]

Step ``k`` takes ``--pairs`` training pairs (``auditor.rl.grpo.pick_pairs``: cycling through
the flaw combinations, a fixed order within each, so steps do not repeat pairs early) and runs
``--group`` episodes on BOTH items of each pair (flawed and clean) against the policy served
at ``--endpoint`` as ``--model`` (vLLM with the current LoRA), with the real tools. About
``--code-only-share`` of the pairs are audited code-only, as for real notebooks (fixed per
pair, the rule the teacher trajectories use). Each line of ``--out``: ``group`` (the item
id), ``sample``, ``messages`` (as the policy saw and wrote them), ``score`` and ``reward``
(``auditor.env.score``). Only the train split is used (never val or test templates).
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from auditor.env import score as es  # noqa: E402
from auditor.env.cases import item_case, read_items  # noqa: E402
from auditor.env.env import AuditEnv  # noqa: E402
from auditor.rl.grpo import pick_pairs, step_metrics  # noqa: E402
from auditor.sft.splits import split_of  # noqa: E402


def runnable_pair(pair_id: str, code_only_share: float) -> bool:
    """Same rule as scripts/build_trajectories.py."""
    return zlib.crc32(("run:" + pair_id).encode()) % 1000 >= 1000 * code_only_share


def main() -> None:
    from run_agent import chat, run_episode

    ap = argparse.ArgumentParser()
    ap.add_argument("--step", type=int, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--source", default="data/auditor/gen-v2/items.jsonl.gz")
    ap.add_argument("--endpoint", default="http://localhost:8000/v1")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument("--code-only-share", type=float, default=0.4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--call-cost", type=float, default=0.05,
                    help="reward cost per tool call (auditor.env.score.reward)")  # fmt: skip
    args = ap.parse_args()

    src = Path(args.source) if Path(args.source).is_absolute() else ROOT / args.source
    items = {it["id"]: it for it in read_items(src)}
    pairs: dict[str, dict] = {}
    by_type: dict[str, list[str]] = {}
    for it in items.values():
        if split_of(it) != "train":
            continue
        pairs.setdefault(it["pair_id"], {})[it["role"]] = it
        if it["role"] == "flawed":
            by_type.setdefault("+".join(it["injected"]), []).append(it["pair_id"])
    chosen = pick_pairs(by_type, args.pairs, args.step, args.seed)
    jobs = [(pairs[pid][role], j, runnable_pair(pid, args.code_only_share))
            for pid in chosen for role in ("flawed", "control") for j in range(args.group)]  # fmt: skip

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        out.unlink()  # a step is re-run whole: its rollouts come from one policy
    lock = threading.Lock()

    def one(item: dict, j: int, runnable: bool) -> dict:
        case = item_case(item)
        env = AuditEnv(case, max_calls=args.max_calls, runnable=runnable)
        error = None
        try:
            messages = run_episode(
                env, lambda m: chat(args.endpoint, args.model, m, args.temperature)
            )
        except Exception as e:  # noqa: BLE001 - one failed episode is scored as no answer
            messages, error = [], f"{type(e).__name__}: {e}"
        if messages and messages[-1]["role"] == "error":
            error = messages.pop()["content"]
        for m in messages:
            m.pop("_usage", None)
        printed = (env.first_run or {}).get("printed", "")
        s = es.score_episode(env.answer, es.labels(item), env.calls, printed, case.code, runnable)
        rec = {"step": args.step, "group": item["id"], "sample": j, "runnable": runnable,
               "messages": messages, "score": s, "reward": es.reward(s, args.call_cost),
               **({"error": error} if error else {})}  # fmt: skip
        with lock, out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        return rec

    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        recs = list(ex.map(lambda job: one(*job), jobs))
    metrics = {"step": args.step, "model": args.model, "pairs": chosen, **step_metrics(recs)}
    out.with_suffix(".metrics.json").write_text(json.dumps(metrics, indent=1) + "\n")
    print(json.dumps({k: v for k, v in metrics.items() if k != "pairs"}))


if __name__ == "__main__":
    main()
