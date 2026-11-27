"""Pick the GRPO v8 checkpoint on the VALIDATION side of the v8 split (15 notebooks), never the
test side: every saved adapter (and the starting SFT adapter) audits the val notebooks code-only
(one episode each, as the real-notebook evaluation does); the best micro F1 wins (ties: higher
precision, then the earlier step). Writes <out>/selection.json and copies the winner to
<out>/selected-lora.

    python select_ckpt_v8.py --out ./grpo-v8-out --init ./auditor-lora [--every 5]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

from cluster_common import HERE, MODEL, bundle_dir, lora_rank, sh, start_vllm, stop, work_copy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="the GRPO output folder (adapters/step-NNN)")
    ap.add_argument("--init", default=str(HERE / "auditor-lora"), help="the SFT adapter (step 'init')")
    ap.add_argument("--every", type=int, default=5, help="use the kept adapters whose step is a multiple of this (train_grpo --save-every), and the last")
    ap.add_argument("--envs", default=str(HERE / "envs"))
    ap.add_argument("--work", default=str(HERE / "work"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--gpu-util", type=float, default=0.45)
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    out = Path(args.out).resolve()
    steps = sorted(out.glob("adapters/step-*"))
    if not steps:
        raise SystemExit(f"no adapters in {out}/adapters")
    chosen = [p for p in steps if int(p.name[5:]) > 0 and int(p.name[5:]) % args.every == 0]
    if steps[-1] not in chosen:
        chosen.append(steps[-1])
    cands = {"init": Path(args.init).resolve(), **{p.name.replace("-", ""): p for p in chosen}}
    print("candidates:", {k: str(v) for k, v in cands.items()}, flush=True)

    bundle = bundle_dir(None)
    work = work_copy(bundle, Path(args.work))
    split = json.loads((work / "data/real/split_v8.json").read_text())
    val = [n for n in split["notebooks"] if n["side"] == "val"]
    runs = out / "selection"
    runs.mkdir(exist_ok=True)
    lists = {}
    for s in ("audited", "real2"):
        lists[s] = runs / f"val_{s}.txt"
        lists[s].write_text("".join(f"{bundle / n['file']}\n" for n in val if n["set"] == s))

    tools_py = str(Path(args.envs) / "tools" / "bin" / "python")
    vllm_bin = str(Path(args.envs) / "vllm" / "bin" / "vllm")
    rank = max(lora_rank(p) for p in cands.values())
    server = start_vllm(vllm_bin, runs / "vllm.log", "0", args.port, 24576, args.gpu_util, "half",
                        MODEL, loras=cands, max_loras=len(cands), rank=rank)  # fmt: skip
    try:
        for name in cands:
            for s, lst in lists.items():
                if lst.read_text().strip():
                    sh(f"cd {work} && {tools_py} scripts/run_agent.py --policy endpoint "
                       f"--endpoint http://localhost:{args.port}/v1 --model {name} "
                       f"--workers {args.workers} --notebook-list {lst} --code-only "
                       f"--out {runs / f'{name}_{s}_code_only.jsonl'}")  # fmt: skip
    finally:
        stop(server)

    score = HERE / "score_split_v8.py"
    cmd = [sys.executable, str(score), "--side", "val", "--repo", str(work), "--out", str(runs / "val_scores.json")]
    for name in cands:
        cmd += ["--model", f"{name}={runs / name}_"]
    print(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)
    res = json.loads((runs / "val_scores.json").read_text())["models"]
    order = list(cands)
    best = max(order, key=lambda n: (res[n]["micro_f1"] or 0, res[n]["precision"] or 0, -order.index(n)))
    sel = {"selected": best, "adapter": str(cands[best]), "rule": "max val micro F1, then precision, then earlier",
           "val": {n: {k: res[n][k] for k in ("micro_f1", "micro_f1_ci", "precision", "recall")} for n in order}}  # fmt: skip
    (out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n")
    dst = out / "selected-lora"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(cands[best], dst, ignore=shutil.ignore_patterns("optimizer.pt"))
    print("selected:", best, "->", dst)


if __name__ == "__main__":
    main()
