"""GRPO on top of the SFT auditor, on the cluster (the cluster version of
``kaggle/grpo/grpo.ipynb``; method in ``kaggle/grpo/README.md`` and ``auditor/rl/grpo.py``).

    python train_grpo.py --init-adapter ./auditor-lora --out ./grpo-v7-out

v7_negatives_plan.md step 5: GRPO runs **only if SFT v7 helps**: it refuses to start unless
``--gate`` (``sft-v7-eval/gate.json``, written by ``v7_report.py``) passed (``--force``
overrides). It runs exactly as for v6: the same settings, on the template pairs only, for v6's
54 steps (``--steps``). Because those pairs never show code that does not trade, every
``--neg-every`` steps (and once before the first) the served adapter audits the held-out v7
negatives code-only and the share it flags is logged (``neg_false_alarm``): the early warning
that GRPO brings the over-flagging back.

Two GPUs by default: vLLM serves the current policy on ``--vllm-gpu`` and this process trains
on ``--train-gpu``. Each step:

1. **Rollouts** (``scripts/grpo_rollouts.py`` in ``envs/tools``, against the served adapter):
   ``--pairs`` training pairs, both items of each, ``--group`` episodes per item at
   ``--temperature`` with the real tools, scored by ``auditor.env.score.reward``;
2. **Advantages**: reward minus its group's mean, over the group's standard deviation (groups
   with one reward value carry no signal and are dropped);
3. **Update**: one AdamW step on the auditor's tokens (the SFT assistant-only mask), weighted
   by advantage, averaged over all trained tokens; gradient norm clipped at 1; optional KL
   towards the SFT adapter (``--beta``);
4. the new adapter is saved and loaded into the running server as ``auditor-<step + 1>``.

The next step's rollouts run in the background while this step trains (the policy is one
update behind, as on Kaggle: ~8 instead of ~14 minutes a step on two T4s).

**Resume:** run the same command again. With ``<out>/grpo_log.jsonl`` present it starts from
the adapter and optimizer state of the last logged step and continues the step count (and the
pair schedule). ``--steps`` counts this session's steps; ``--max-hours`` stops it early.

**Output** (``--out``): ``auditor-lora/`` (the final adapter, for ``eval_auditor.py``),
``grpo_log.jsonl`` (per step: reward, verdict accuracy, false alarms, detection, calls,
trained episodes, gradient norm, held-out negatives flagged), ``neg_checks.jsonl``, ``rollouts/step-NNN.jsonl``, ``adapters/step-NNN`` (every
``--save-every`` steps and the last two), ``vllm.log``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

from cluster_common import (CLEAN_ENV, HERE, MODEL, NEGATIVES, bundle_dir, have_fundamentals,
                            lora, lora_rank, negative_notebooks, negatives_summary, sh,
                            start_vllm, stop, work_copy)  # fmt: skip


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--init-adapter", default=str(HERE / "auditor-lora"),
                    help="the SFT adapter to start from (ignored when resuming)")
    ap.add_argument("--out", default=str(HERE / "grpo-v7-out"))
    ap.add_argument("--gate", default=str(HERE / "sft-v7-eval" / "gate.json"),
                    help="v7_report.py's verdict on the SFT v7 evaluation; must pass")
    ap.add_argument("--force", action="store_true", help="start even if the gate did not pass")
    ap.add_argument("--neg-every", type=int, default=5,
                    help="audit the held-out negatives every n steps (0: never)")
    ap.add_argument("--train-negatives", type=int, default=50,
                    help="train-split v7 negatives added to the GRPO prompts as clean items "
                         "(rewarded for clean with no findings; 0: template pairs only, as v6)")
    ap.add_argument("--neg-per-step", type=int, default=1,
                    help="of those, per step (--group episodes each)")
    ap.add_argument("--model", default=MODEL, help="base model id or local folder")
    ap.add_argument("--steps", type=int, default=54,
                    help="steps this session (GRPO v6 ran 54 in its 7 Kaggle hours)")
    ap.add_argument("--max-hours", type=float, default=22.0,
                    help="stop launching steps after this (leave room under the job's time limit)")
    ap.add_argument("--pairs", type=int, default=4, help="training pairs per step")
    ap.add_argument("--group", type=int, default=4,
                    help="episodes per item: pairs x 2 items x group episodes a step")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6,
                    help="Kaggle run 1 (1e-5 with call cost 0.05) halved the tool calls in one step")
    ap.add_argument("--beta", type=float, default=0.0,
                    help="> 0 adds a KL term towards the SFT adapter (one more forward pass)")
    ap.add_argument("--call-cost", type=float, default=0.0,
                    help="reward cost per tool call; 0 because any cost taught the model to "
                         "skip the checks it needs on new code (Kaggle run 1)")
    ap.add_argument("--code-only-share", type=float, default=0.4,
                    help="share of template pairs audited code-only (the real notebooks are all code-only)")
    ap.add_argument("--miss-penalty", type=float, default=0.0,
                    help="reward taken off when a flawed item is called clean (0: v6/v7 reward)")
    ap.add_argument("--real-items", default="",
                    help="v8: data/real/grpo_real_v8.jsonl (make_split_v8.py; in the work copy): real "
                         "training notebooks added code-only, rewarded against the labels ('': off)")
    ap.add_argument("--real-per-step", type=int, default=4, help="real notebooks per step")
    ap.add_argument("--max-len", type=int, default=8192, help="longer episodes are not trained on")
    ap.add_argument("--workers", type=int, default=min(16, os.cpu_count() or 4),
                    help="rollout episodes in parallel (the tools run on the CPUs)")
    ap.add_argument("--save-every", type=int, default=10, help="keep every n-th step's adapter")
    ap.add_argument("--vllm-gpu", default="1")
    ap.add_argument("--train-gpu", default="0",
                    help="may equal --vllm-gpu on a large GPU (then lower --gpu-util)")
    ap.add_argument("--gpu-util", type=float, default=None,
                    help="vLLM memory share (default 0.90 on its own GPU, 0.40 when shared)")
    ap.add_argument("--max-model-len", type=int, default=16384)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dtype", default="half", help="vLLM --dtype")
    ap.add_argument("--bf16", action="store_true", help="bf16 compute in the trainer (A100/H100)")
    ap.add_argument("--no-4bit", dest="four_bit", action="store_false",
                    help="train on the full-precision base instead of NF4 (more memory)")
    ap.add_argument("--bundle", default=None, help="default: ./bundle")
    ap.add_argument("--work", default=str(HERE / "work"), help="writable copy of the bundle's repo")
    ap.add_argument("--envs", default=str(HERE / "envs"), help="from setup_envs.sh")
    return ap.parse_args()


def main() -> None:
    args = parse_args()
    # the trainer sees only its GPU (as device 0); set before torch is imported
    os.environ["CUDA_VISIBLE_DEVICES"] = args.train_gpu
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    t0 = time.time()

    gate = Path(args.gate)
    verdict = json.loads(gate.read_text()) if gate.exists() else None
    if not (verdict and verdict.get("pass")) and not args.force:
        raise SystemExit(
            f"GRPO gate not passed ({gate}: {verdict['reasons'] if verdict else 'missing'}).\n"
            "v7_negatives_plan.md step 5: GRPO only if SFT v7 improves real-notebook precision "
            "without wrecking the synthetic test. Evaluate SFT v7 first (run_eval.sh), or pass "
            "--force to run anyway.")
    print("gate:", "passed" if verdict and verdict.get("pass") else "overridden (--force)")

    out = Path(args.out).resolve()
    rollouts, adapters = out / "rollouts", out / "adapters"
    rollouts.mkdir(parents=True, exist_ok=True)
    adapters.mkdir(exist_ok=True)
    log_path = out / "grpo_log.jsonl"
    done = [json.loads(ln) for ln in log_path.read_text().splitlines() if ln.strip()] \
        if log_path.exists() else []  # fmt: skip
    start = done[-1]["step"] + 1 if done else 0
    init = adapters / f"step-{start - 1:03d}" if done else Path(args.init_adapter).resolve()
    if not (init / "adapter_config.json").exists():
        raise SystemExit(f"no adapter at {init}" + (" (the last logged step's)" if done else
                         ": pass --init-adapter (the SFT output, auditor-lora/)"))  # fmt: skip
    if done:
        print(f"resuming: {len(done)} steps logged, starting at step {start} from {init}")

    bundle = bundle_dir(args.bundle)
    args.bundle_abs = str(Path(bundle).resolve())
    work = work_copy(bundle, Path(args.work))
    tools_py = str(Path(args.envs) / "tools" / "bin" / "python")
    vllm_bin = str(Path(args.envs) / "vllm" / "bin" / "vllm")
    source = "data/auditor/baseline/train_items.jsonl.gz"
    from gzip import decompress

    text = decompress((work / source).read_bytes()).decode()
    print(sum(1 for ln in text.splitlines() if ln.strip()), "training items")
    if '"family": "fundamental"' in text and not have_fundamentals(work):
        raise SystemExit("the training items include fundamental templates: pack the bundle "
                         "with the fundamentals (pack_bundle.py adds them from data/)")  # fmt: skip

    # the tool specs the rollouts send to the server (scripts/run_agent.py), for the template
    sh(f"cd {work} && {tools_py} -c 'import json; from auditor.env.env import TOOL_SPECS; "
       "json.dump(TOOL_SPECS, open(\"tools.json\", \"w\"))'")  # fmt: skip
    tools = json.loads((work / "tools.json").read_text())

    shared = args.vllm_gpu == args.train_gpu
    util = args.gpu_util or (0.40 if shared else 0.90)
    rank = lora_rank(init)
    first = f"auditor-{start}"
    server = start_vllm(vllm_bin, out / "vllm.log", args.vllm_gpu, args.port, args.max_model_len,
                        util, args.dtype, args.model, loras={first: init}, max_loras=2, rank=rank,
                        runtime_lora=True)  # fmt: skip
    try:
        train(args, out, rollouts, adapters, log_path, start, init, first, work, tools_py,
              source, tools, server, t0)  # fmt: skip
    finally:
        stop(server)


def _load(name: str, path: Path):  # repo modules by path: the trainer env lacks the tools' deps
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def train(args, out, rollouts, adapters, log_path, start, init, served, work, tools_py, source,
          tools, server, t0) -> None:  # fmt: skip
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    multiturn = _load("multiturn", work / "auditor/sft/multiturn.py")
    grpo = _load("grpo", work / "auditor/rl/grpo.py")
    chat_tok = AutoTokenizer.from_pretrained(args.model)
    dtype = torch.bfloat16 if args.bf16 else torch.float16
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=dtype,
                               bnb_4bit_use_double_quant=True) if args.four_bit else None  # fmt: skip
    base = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=quant,
                                                device_map={"": 0}, torch_dtype=dtype,
                                                attn_implementation="sdpa")  # fmt: skip
    base.config.use_cache = False
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    base.enable_input_require_grads()
    model = PeftModel.from_pretrained(base, str(init), is_trainable=True)  # adapter "default"
    if args.beta:
        ref_path = Path(args.init_adapter).resolve()
        model.load_adapter(str(ref_path), adapter_name="ref")  # frozen SFT copy for the KL term
        model.set_adapter("default")
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"trainable: {sum(p.numel() for p in params) / 1e6:.1f}M parameters")
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    if (init / "optimizer.pt").exists():
        opt.load_state_dict(torch.load(init / "optimizer.pt", map_location="cuda:0"))
        print("optimizer state restored from", init)
    print(f"GPU memory: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)

    loaded = [served]  # adapters loaded in the server
    last_step = start + args.steps - 1
    neg_list = negative_notebooks(work, "val") if args.neg_every else None
    if args.neg_every and neg_list is None:
        print("no negatives in the bundle: the over-flagging check is off")

    def neg_check(model_name: str, step: int) -> float | None:
        """Share of the held-out negatives the served ``model_name`` flags (code only)."""
        if neg_list is None:
            return None
        run = rollouts / f"neg-{model_name}.jsonl"
        try:
            sh(f"cd {work} && {tools_py} scripts/run_agent.py --policy endpoint "
               f"--endpoint http://localhost:{args.port}/v1 --model {model_name} "
               f"--workers {args.workers} --notebook-list {neg_list} --code-only --out {run}")  # fmt: skip
            s = negatives_summary(run)
        except Exception:  # noqa: BLE001 - a failed check must not stop training
            traceback.print_exc()
            return None
        with (out / "neg_checks.jsonl").open("a") as fh:
            fh.write(json.dumps({"after_step": step, "model": model_name, **s}) + "\n")
        print(f"held-out negatives, {model_name}: flagged {s['flagged']}/{s['episodes']}", flush=True)
        return s["false_alarm_rate"]

    if start == 0:
        neg_check(served, -1)  # the SFT adapter: the reference for the checks below

    def out_of_time() -> bool:
        return time.time() - t0 > args.max_hours * 3600

    def launch(step: int, model_name: str):
        """Rollouts for ``step`` in the background (the server's GPU and the CPUs) while this
        process trains."""
        path = rollouts / f"step-{step:03d}.jsonl"
        cmd = (f"cd {work} && {tools_py} scripts/grpo_rollouts.py --step {step} "
               f"--model {model_name} --endpoint http://localhost:{args.port}/v1 --out {path} "
               f"--source {source} --pairs {args.pairs} --group {args.group} "
               f"--temperature {args.temperature} --workers {args.workers} "
               f"--call-cost {args.call_cost} --code-only-share {args.code_only_share} "
               f"--miss-penalty {args.miss_penalty}")  # fmt: skip
        if args.train_negatives > 0 and args.neg_per_step > 0 and (work / NEGATIVES).exists():
            cmd += (f" --negatives {NEGATIVES} --neg-pool {args.train_negatives} "
                    f"--neg-per-step {args.neg_per_step}")  # fmt: skip
        if args.real_items and args.real_per_step > 0:
            if not (work / args.real_items).exists():
                raise SystemExit(f"no {args.real_items} in the work copy: run make_split_v8.py")
            cmd += (f" --real-items {args.real_items} --real-root {args.bundle_abs} "
                    f"--real-per-step {args.real_per_step}")  # fmt: skip
        print(">", cmd, flush=True)
        return subprocess.Popen(cmd, shell=True, env=CLEAN_ENV), path, model_name

    def save(step: int) -> Path:
        path = adapters / f"step-{step:03d}"
        model.save_pretrained(str(path), selected_adapters=["default"])
        torch.save(opt.state_dict(), path / "optimizer.pt")
        return path

    pending = launch(start, served) if start <= last_step else None
    step = start
    while pending is not None:
        t_step = time.time()
        proc, path, used = pending
        if proc.wait() != 0:
            print(f"rollouts for step {step} failed; stopping (the last adapter is kept)")
            break
        nxt = step + 1
        # the next step's rollouts start now, from the adapter served so far (one update
        # behind the one this step trains: the usual asynchronous approximation)
        pending = launch(nxt, served) if nxt <= last_step and not out_of_time() else None
        try:
            recs = [json.loads(ln) for ln in path.read_text().splitlines() if ln.strip()]
            adv = grpo.group_advantages(recs)
            rows, advs, too_long = [], [], 0
            for i, a in adv.items():
                msgs = [m for m in recs[i]["messages"]
                        if m.get("role") in ("system", "user", "assistant", "tool")]  # fmt: skip
                last = max((k for k, m in enumerate(msgs) if m["role"] == "assistant"),
                           default=None)  # fmt: skip
                if last is None:
                    continue
                try:
                    r = multiturn.tokenize_episode(chat_tok, msgs[: last + 1], tools)
                except ValueError:
                    continue
                if len(r["input_ids"]) > args.max_len:
                    too_long += 1
                    continue
                rows.append(r)
                advs.append(a)
            metrics = json.loads(path.with_suffix(".metrics.json").read_text())
            stats, ooms = {}, 0
            if rows:
                model.train()
                opt.zero_grad(set_to_none=True)
                n_tok = sum(len(grpo.trained_positions(r["labels"])) for r in rows)
                for r, a in zip(rows, advs):
                    try:
                        ref = None
                        if args.beta:
                            with torch.no_grad():
                                model.set_adapter("ref")
                                ref = grpo.token_logps(model, r)
                                model.set_adapter("default")
                        loss, st = grpo.policy_loss(model, [r], [a], beta=args.beta,
                                                    ref_logps=[ref] if ref is not None else None,
                                                    n_tokens=n_tok)  # fmt: skip
                        loss.backward()
                    except torch.cuda.OutOfMemoryError:  # one episode too long for the GPU: skip it
                        ooms += 1
                        loss = ref = None
                        model.set_adapter("default")
                        torch.cuda.empty_cache()
                        continue
                    for k, v in st.items():
                        stats[k] = stats.get(k, 0.0) + (v if k != "tokens" else 0)
                grad_norm = float(torch.nn.utils.clip_grad_norm_(params, 1.0))
                opt.step()
                opt.zero_grad(set_to_none=True)
                torch.cuda.empty_cache()
                stats.update({"grad_norm": grad_norm, "tokens": n_tok})
            # every step gets an adapter (unchanged when nothing was trained), so a resume
            # always finds the last logged step's
            saved = save(step)
            new = f"auditor-{step + 1}"
            lora(args.port, "load", new, saved)
            keep = {new, pending[2] if pending else None}
            for name in [n for n in loaded if n not in keep]:  # no rollout uses it any more
                lora(args.port, "unload", name)
                loaded.remove(name)
            loaded.append(new)
            served = new
            neg_fa = neg_check(new, step) if args.neg_every and (step + 1) % args.neg_every == 0 \
                else None  # fmt: skip
            for old in sorted(adapters.glob("step-*"))[:-2]:  # the last two, and every n-th
                if int(old.name.split("-")[1]) % args.save_every:
                    shutil.rmtree(old, ignore_errors=True)
        except Exception:  # keep what was trained so far
            traceback.print_exc()
            if pending:
                pending[0].kill()
            break
        line = {**{k: v for k, v in metrics.items() if k not in ("pairs", "neg_items", "real_items")},
                "rollout_model": used,
                "trained_episodes": len(rows), "too_long": too_long, "oom_skipped": ooms,
                **stats, "served_next": served,
                **({"neg_false_alarm": neg_fa} if neg_fa is not None else {}),
                "minutes": round((time.time() - t_step) / 60, 1)}  # fmt: skip
        with log_path.open("a") as fh:
            fh.write(json.dumps(line) + "\n")
        print(json.dumps(line), flush=True)
        step = nxt
    if out_of_time():
        print("time limit reached")

    final = sorted(adapters.glob("step-*"))
    if final:
        dst = out / "auditor-lora"
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(final[-1], dst, ignore=shutil.ignore_patterns("optimizer.pt"))
        chat_tok.save_pretrained(str(dst))
        cfg = json.loads((dst / "adapter_config.json").read_text())
        cfg["base_model_name_or_path"] = args.model
        (dst / "adapter_config.json").write_text(json.dumps(cfg, indent=1))
        shutil.make_archive(str(out / "auditor-lora"), "zip", dst)
        print("final adapter:", final[-1].name, "->", dst)
    if log_path.exists():
        print("step reward accuracy false_alarms detection calls trained neg_flagged")
        for ln in log_path.read_text().splitlines():
            s = json.loads(ln)
            print(s["step"], s.get("mean_reward"), s.get("verdict_accuracy"),
                  s.get("false_alarm_rate"), s.get("detection_rate"), s.get("mean_calls"),
                  s.get("trained_episodes"), s.get("neg_false_alarm", ""))  # fmt: skip


if __name__ == "__main__":
    main()
