"""Evaluate the multi-turn auditor on the cluster (the cluster version of
``kaggle/baseline/baseline.ipynb``, set up for v7_negatives_plan.md step 4).

    python eval_auditor.py --adapter sft=./auditor-lora --runs ./sft-v7-eval         # SFT v7
    python eval_auditor.py --adapter sft=./grpo-v7-out/auditor-lora --runs ./grpo-v7-eval
    python eval_auditor.py --suites smoke,neg_val --runs ./check                       # quick check

then ``python v7_report.py --runs ./sft-v7-eval`` (``run_eval.sh`` does both).

The model is served by vLLM on one GPU (base model, each adapter as its own served model);
the tools run the code on the CPUs next to it, in ``envs/tools`` (the library versions the
items were generated with). As the plan says, the untrained model is not run (``RUN_BASE =
False``; ``--with-base`` runs it too). Suites (``--suites``; default: all but ``real``):

* ``smoke``: 2 episodes per policy;
* ``test_tools`` / ``test_code_only``: ``--pairs-per-type`` test pairs per flaw combination
  (both items), with the tools and code only;
* ``fund``: the held-out fundamental template (with tools and code only), and ``fund_pl``:
  all held-out ``PUBLICATION_LAG`` pairs (needs the fundamentals in the bundle);
* ``neg_val``: the held-out v7 negatives (``neg-v1`` val split: code that does not trade and
  clean backtests unlike our templates, never trained on), code only, as the SFT episodes
  showed them; every right answer is clean (``<prefix>neg_val.negatives.json``);
* ``real``: the real development notebooks, code only (no labels; answers to read; not run
  by default);
* ``audited``: the 29 hand-audited notebooks, code only, scored by
  ``scripts/score_real_audit.py``;
* ``real2``: the 92 newly labelled notebooks, code only, plus the rules baseline on them
  (scored locally with ``scripts/real_table.py``).

Each policy's files are prefixed with its adapter name (``sft_test_tools.jsonl``); the base
model has no prefix, as on Kaggle. Name the adapter ``sft`` (the default) so the folder fits
the plan's table rows (``runs/kaggle-sft-v7-eval/sft_``, ``runs/kaggle-grpo-v7-eval/sft_``). Runs resume: episodes already in an output file are
skipped. Results: ``<runs>/*.summary.json``, ``<runs>/summary.json`` and ``<runs>.zip``; unzip
into ``runs/<name>/`` in the repository.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from cluster_common import (HERE, MODEL, bundle_dir, have_fundamentals, lora_rank,
                            negative_notebooks, negatives_summary, sh, start_vllm, stop,
                            work_copy)  # fmt: skip

SUITES = ("smoke", "test_tools", "test_code_only", "fund", "fund_pl", "audited", "real2", "neg_val",
          "real")
DEFAULT_SUITES = SUITES[:-1]  # the plan's step 4: synthetic test, the 29, the 92, negatives
KEEP = ("episodes", "answered", "errors", "valid_rate", "verdict_accuracy", "false_alarm_rate",
        "detection_rate", "macro_f1", "localization_accuracy", "severity_accuracy",
        "grounded_rate", "mean_calls", "mean_reward", "prompt_tokens")  # fmt: skip


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--adapter", action="append", default=[], metavar="NAME=PATH",
                    help="a LoRA adapter to evaluate (repeatable); NAME prefixes its files")
    ap.add_argument("--with-base", action="store_true",
                    help="also run the untrained base model (the plan: RUN_BASE = False)")
    ap.add_argument("--model", default=MODEL, help="base model id or local folder")
    ap.add_argument("--suites", default=",".join(DEFAULT_SUITES), help=f"comma-separated: {SUITES}")
    ap.add_argument("--pairs-per-type", type=int, default=6,
                    help="test pairs per flaw combination (9 combinations x 2 items each)")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4),
                    help="episodes in parallel (the tools run the code on the CPUs)")
    ap.add_argument("--bundle", default=None, help="default: ./bundle")
    ap.add_argument("--work", default=str(HERE / "work"), help="writable copy of the bundle's repo")
    ap.add_argument("--runs", default=str(HERE / "sft-v7-eval"), help="output folder")
    ap.add_argument("--envs", default=str(HERE / "envs"), help="from setup_envs.sh")
    ap.add_argument("--gpu", default="0", help="the GPU vLLM uses")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-model-len", type=int, default=24576,
                    help="real notebooks need ~12K prompt tokens; 24K leaves room")
    ap.add_argument("--gpu-util", type=float, default=0.90)
    ap.add_argument("--dtype", default="half", help="vLLM --dtype (half = what Kaggle used)")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    unknown = set(suites) - set(SUITES)
    if unknown:
        raise SystemExit(f"unknown suites {sorted(unknown)}; choose from {SUITES}")
    adapters = {}
    for spec in args.adapter:
        name, _, path = spec.partition("=")
        if not path:
            name, path = "sft", spec
        p = Path(path).resolve()
        if not (p / "adapter_config.json").exists():
            raise SystemExit(f"no adapter_config.json in {p}")
        adapters[name] = p
    policies = [(f"{n}_", n) for n in adapters]  # (file prefix, served model name)
    if args.with_base or not adapters:
        policies.append(("", args.model))

    bundle = bundle_dir(args.bundle)
    work = work_copy(bundle, Path(args.work))
    runs = Path(args.runs).resolve()
    runs.mkdir(parents=True, exist_ok=True)
    tools_py = str(Path(args.envs) / "tools" / "bin" / "python")
    vllm_bin = str(Path(args.envs) / "vllm" / "bin" / "vllm")
    fundamentals = have_fundamentals(work)
    print("bundle:", bundle, "| fundamentals:", fundamentals)
    print("policies:", policies, "| suites:", suites, flush=True)

    rank = max((lora_rank(p) for p in adapters.values()), default=0)
    server = start_vllm(vllm_bin, runs / "vllm.log", args.gpu, args.port, args.max_model_len,
                        args.gpu_util, args.dtype, args.model, loras=adapters or None,
                        max_loras=max(1, len(adapters)), rank=rank)  # fmt: skip
    endpoint = f"http://localhost:{args.port}/v1"

    def agent(out: str, extra: str, model: str) -> Path:
        sh(f"cd {work} && {tools_py} scripts/run_agent.py --policy endpoint --endpoint {endpoint} "
           f"--model {model} --workers {args.workers} --out {runs / out} {extra}")  # fmt: skip
        return runs / out

    def listed(name: str) -> Path | None:
        """``<bundle>/<name>.txt`` with absolute paths, or None when the bundle has none."""
        txt = bundle / f"{name}.txt"
        paths = [ln.strip() for ln in txt.read_text().splitlines() if ln.strip()] if txt.exists() else []
        if not paths:
            print(f"skipped {name}: no notebooks in the bundle (pack it with --repos)")
            return None
        out = runs / f"{name}_abs.txt"
        out.write_text("".join(f"{bundle / p}\n" for p in paths))
        print(len(paths), name, "notebooks")
        return out

    base = work / "data" / "auditor" / "baseline"
    source = "data/auditor/baseline/test_items.jsonl.gz"
    fund_src = "data/auditor/baseline/test_items_fund.jsonl.gz"
    ppt = f"--pairs-per-type {args.pairs_per_type}"
    try:
        for prefix, model in policies:
            if "smoke" in suites:
                agent(f"{prefix}smoke.jsonl", f"--source {source} --pairs-per-type 1 --limit 2", model)
            if "test_tools" in suites:
                agent(f"{prefix}test_tools.jsonl", f"--source {source} {ppt}", model)
            if "test_code_only" in suites:
                agent(f"{prefix}test_code_only.jsonl", f"--source {source} {ppt} --code-only", model)
            fund_ok = fundamentals and (work / fund_src).exists()
            if "fund" in suites and fund_ok:
                agent(f"{prefix}fund_test_tools.jsonl", f"--source {fund_src} {ppt}", model)
                agent(f"{prefix}fund_test_code_only.jsonl", f"--source {fund_src} {ppt} --code-only",
                      model)  # fmt: skip
            if "fund_pl" in suites and fund_ok:
                from gzip import decompress

                lines = decompress((work / fund_src).read_bytes()).decode().splitlines()
                pl = [json.loads(ln)["id"] for ln in lines
                      if ln.strip() and "PUBLICATION_LAG" in json.loads(ln)["injected"]]  # fmt: skip
                ids = base / "test_ids_publication_lag.jsonl"
                ids.write_text("".join(json.dumps({"id": i}) + "\n" for i in pl))
                print(len(pl), "PUBLICATION_LAG items")
                rel = ids.relative_to(work).as_posix()
                agent(f"{prefix}fund_pl_tools.jsonl", f"--source {fund_src} --items {rel}", model)
                agent(f"{prefix}fund_pl_code_only.jsonl",
                      f"--source {fund_src} --items {rel} --code-only", model)  # fmt: skip
            if {"fund", "fund_pl"} & set(suites) and not fund_ok:
                print("skipped fund / fund_pl: no fundamentals in the bundle")
            if "neg_val" in suites:
                lst = negative_notebooks(work, "val")
                if lst is None:
                    print("skipped neg_val: no data/auditor/neg-v1/items.jsonl in the bundle")
                else:
                    run = agent(f"{prefix}neg_val.jsonl", f"--notebook-list {lst} --code-only", model)
                    neg = negatives_summary(run)
                    (runs / f"{prefix}neg_val.negatives.json").write_text(json.dumps(neg, indent=1))
                    print("held-out negatives:", json.dumps(neg))
            if "real" in suites and (lst := listed("notebooks")):
                agent(f"{prefix}real_code_only.jsonl", f"--notebook-list {lst} --code-only", model)
            if "audited" in suites and (lst := listed("audited")):
                run = agent(f"{prefix}audited_code_only.jsonl", f"--notebook-list {lst} --code-only",
                            model)  # fmt: skip
                sh(f"cd {work} && {tools_py} scripts/score_real_audit.py --run {run} "
                   f"--out {runs / (prefix + 'audited_score')}")  # fmt: skip
            if "real2" in suites and (lst := listed("real2")):
                agent(f"{prefix}real2_code_only.jsonl", f"--notebook-list {lst} --code-only", model)
        if "real2" in suites and (lst := listed("real2")):  # the rules baseline: CPU, no model
            sh(f"cd {work} && {tools_py} scripts/run_agent.py --policy rules --notebook-list {lst} "
               f"--code-only --out {runs / 'rules_real2_code_only.jsonl'}")  # fmt: skip
    finally:
        stop(server)

    summary = {}
    for f in sorted(runs.glob("*.summary.json")):
        s = json.loads(f.read_text())
        summary[f.name.removesuffix(".summary.json")] = {k: s.get(k) for k in KEEP if k in s}
    (runs / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for name, s in summary.items():
        print(name, json.dumps(s))
    z = shutil.make_archive(str(runs), "zip", runs)
    print("results:", runs, "| archive:", z)


if __name__ == "__main__":
    main()
