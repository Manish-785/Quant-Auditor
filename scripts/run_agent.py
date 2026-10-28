"""Run the multi-turn auditor on test items or real notebooks and score it.

    # a prompted model behind an OpenAI-compatible server (e.g. on Kaggle:
    #   vllm serve Qwen/Qwen3-4B-Instruct-2507 --enable-auto-tool-choice --tool-call-parser hermes)
    python scripts/run_agent.py --policy endpoint --endpoint http://localhost:8000/v1 \
        --model Qwen/Qwen3-4B-Instruct-2507 --items data/auditor/sft-v2/test.jsonl --limit 50

    # fixed rules on the code (no model, no tools): the floor (auditor/env/rules.py)
    python scripts/run_agent.py --policy rules --pairs-per-type 6 --code-only         --source data/auditor/baseline/test_items.jsonl.gz --out runs/rules/rules_test_code_only.jsonl

    # the scripted teacher (an upper bound that knows the labels; checks the pipeline)
    python scripts/run_agent.py --policy teacher --items data/auditor/sft-v2/test.jsonl --limit 10

    # a real notebook (no labels: answers only)
    python scripts/run_agent.py --policy endpoint ... --notebook path/to/notebook.ipynb \
        --python path/to/notebook-env/bin/python

``--items`` takes any JSONL whose lines have an ``id`` of a generated item (the sft-v2 split
files do); the items themselves are read from ``--source`` (gen-v2 items). Or
``--pairs-per-type N`` samples N pairs per flaw combination from ``--splits`` (both items of
each pair; the same pairs every run). ``--workers`` runs episodes in parallel (tools run on
the CPU while the model serves the others).

Writes one line per episode to ``--out`` (answer, calls, transcript, score, prompt tokens of
the longest turn) as it goes, so a run that stops can be resumed with the same command, and
``<out>.summary.json``: the aggregate metrics (``auditor.sft.score.aggregate``), mean tool
calls and reward, valid answers, errors and prompt-token percentiles.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from auditor.env import score as es  # noqa: E402
from auditor.env.cases import item_case, notebook_case, read_items  # noqa: E402
from auditor.env.env import FINAL, TOOL_SPECS, AuditEnv  # noqa: E402
from auditor.env.parsing import answer_from_text, calls_from_text, text_outside_calls  # noqa: E402
from auditor.sft.score import aggregate  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def chat(endpoint: str, model: str, messages: list[dict], temperature: float,
         api_key: str | None = None, max_tokens: int = 1024) -> dict:  # fmt: skip
    """One assistant turn from an OpenAI-compatible /chat/completions endpoint (our vLLM
    server, or a hosted model behind a proxy with ``api_key``, e.g. Kaggle's model proxy).
    Rate limits (429) and server errors are retried with growing waits; other client errors
    end the episode."""
    body = {"model": model, "messages": messages, "tools": TOOL_SPECS, "tool_choice": "auto",
            "max_tokens": max_tokens}  # fmt: skip
    if temperature is not None:  # some hosted models refuse the parameter (Claude Sonnet 5.5)
        body["temperature"] = temperature
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        endpoint.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(), headers=headers
    )
    attempts = 6
    for attempt in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=300) as resp:
                data = json.loads(resp.read())
            return {**data["choices"][0]["message"], "_usage": data.get("usage")}
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:500]
            retry = e.code == 429 or e.code >= 500
            if not retry or attempt == attempts - 1:  # e.g. the context is too long: give up
                raise RuntimeError(f"endpoint answered {e.code}: {detail}") from e
        except (urllib.error.URLError, TimeoutError) as e:
            if attempt == attempts - 1:
                raise RuntimeError(f"endpoint unreachable: {e}") from e
        time.sleep(min(120, 10 * 2**attempt))
    raise AssertionError("unreachable")


NOTHING_SUBMITTED = (
    "No tool call was recorded, so nothing has been submitted yet. Call a tool, or call "
    "submit_audit with your verdict and findings."
)


def run_episode(env: AuditEnv, policy, max_turns: int = 12) -> list[dict]:
    """Drive one episode; ``policy(messages) -> assistant message`` (OpenAI format).

    A turn without structured tool calls is read as text (:mod:`auditor.env.parsing`):
    ``<tool_call>`` blocks the server could not parse are recovered leniently and recorded
    as proper tool calls; a JSON answer in the text (bare or in a ```json fence) is
    submitted; otherwise the model is told exactly why nothing happened."""
    messages = env.reset()
    for turn in range(max_turns):
        try:
            msg = policy(messages)
        except RuntimeError as e:  # the endpoint failed: the episode ends without an answer
            messages.append({"role": "error", "content": str(e)})
            break
        content = msg.get("content") or ""
        calls = msg.get("tool_calls") or []
        if not calls:
            found, problems = calls_from_text(content)
            if found:  # recovered: keep the transcript in the structured format
                calls = [{"id": f"text_{turn}_{k}", "type": "function",
                          "function": {"name": name, "arguments": json.dumps(args)}}
                         for k, (name, args) in enumerate(found)]  # fmt: skip
                content = text_outside_calls(content)
        messages.append({"role": "assistant", "content": content,
                         **({"tool_calls": calls} if calls else {})})  # fmt: skip
        if not calls:
            if problems:
                feedback = (f"Your tool call could not be read: {problems[0]}. Write the "
                            "arguments as valid JSON (inside a string, write a line break "
                            "as \\n). Nothing has been run or submitted.")  # fmt: skip
            else:
                answer = answer_from_text(content)
                feedback = (f"submit_audit: {env.step(FINAL, answer)}" if answer is not None
                            else NOTHING_SUBMITTED)  # fmt: skip
            if not env.done:
                messages.append({"role": "user", "content": feedback})
                continue
        for c in calls:
            fn = c.get("function", {})
            obs = env.step(fn.get("name", ""), fn.get("arguments") or {})
            messages.append({"role": "tool", "tool_call_id": c.get("id", ""),
                             "name": fn.get("name", ""), "content": obs})  # fmt: skip
            if env.done:
                break
        if env.done:
            break
    return messages


def sample_pairs(items: dict[str, dict], per_type: int, splits: tuple[str, ...]) -> list[str]:
    """Item ids of ``per_type`` pairs per injected flaw combination (both items of each pair),
    from the given splits; the same pairs every time (pair-id hash)."""
    from auditor.sft.splits import split_of

    by_type: dict[str, list[str]] = {}
    for it in items.values():
        if it["role"] == "flawed" and split_of(it) in splits:
            by_type.setdefault("+".join(it["injected"]), []).append(it["pair_id"])
    chosen = {pid for pids in by_type.values()
              for pid in sorted(pids, key=lambda s: zlib.crc32(s.encode()))[:per_type]}  # fmt: skip
    return sorted(i for i, it in items.items() if it["pair_id"] in chosen)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", choices=("endpoint", "teacher", "rules"), required=True)
    ap.add_argument("--endpoint", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--temperature", default=0.0,
                    type=lambda v: None if str(v).lower() == "none" else float(v),
                    help="'none' leaves it to the model's default (hosted models that refuse it)")
    ap.add_argument("--items", default=None, help="JSONL with item ids (e.g. sft-v2 test)")
    ap.add_argument("--source", default="data/auditor/gen-v2/items.jsonl.gz")
    ap.add_argument(
        "--pairs-per-type",
        type=int,
        default=None,
        help="instead of --items: this many pairs per flaw combination from --splits",
    )
    ap.add_argument("--splits", default="test", help="comma-separated, for --pairs-per-type")
    ap.add_argument("--notebook", nargs="*", default=[])
    ap.add_argument("--notebook-list", default=None, help="file with one notebook path a line")
    ap.add_argument("--python", default=None, help="interpreter for real notebooks")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--max-calls", type=int, default=6)
    ap.add_argument(
        "--code-only",
        action="store_true",
        help="audit without running the code (tools unavailable), as for most notebooks",
    )
    ap.add_argument("--workers", type=int, default=1, help="episodes run in parallel")
    ap.add_argument("--api-key-env", default=None,
                    help="environment variable holding the endpoint's API key (hosted models)")
    ap.add_argument("--max-tokens", type=int, default=1024, help="per assistant turn")
    ap.add_argument("--out", default="runs/agent.jsonl")
    args = ap.parse_args()

    cases = []
    if args.items or args.pairs_per_type:
        items = {it["id"]: it for it in read_items(ROOT / args.source)}
        if args.pairs_per_type:
            ids = sample_pairs(items, args.pairs_per_type, tuple(args.splits.split(",")))
        else:
            lines = (ROOT / args.items).read_text(encoding="utf-8").splitlines()
            ids = [json.loads(ln)["id"] for ln in lines if ln.strip()]
        pairs: dict[str, dict] = {}
        for it in items.values():
            pairs.setdefault(it["pair_id"], {})[it["role"]] = it
        for i in ids[: args.limit]:
            it = items[i]
            partner = pairs[it["pair_id"]].get("control" if it["role"] == "flawed" else "flawed")
            cases.append((i, lambda it=it: item_case(it), es.labels(it), (it, partner)))
    notebooks = list(args.notebook)
    if args.notebook_list:
        lines = Path(args.notebook_list).read_text(encoding="utf-8").splitlines()
        notebooks += [ln.strip() for ln in lines if ln.strip() and not ln.startswith("#")]
    for nb in notebooks:
        cases.append((nb, lambda nb=nb: notebook_case(nb, python=args.python), None, None))

    out = Path(args.out) if Path(args.out).is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():  # resume: episodes already written are kept, except those the
        for ln in out.read_text(encoding="utf-8").splitlines():  # endpoint failed (quota...)
            if ln.strip():
                rec = json.loads(ln)
                if "endpoint" not in str(rec.get("error", "")):
                    done[rec["id"]] = rec
    todo = [c for c in cases if c[0] not in done]
    print(f"{len(cases)} episodes, {len(done)} already done, {len(todo)} to run", flush=True)
    runnable = not args.code_only
    lock = threading.Lock()

    def one(cid, make_case, label, pair) -> dict:
        case = make_case()
        env = AuditEnv(case, max_calls=args.max_calls, runnable=runnable)
        error, usage = None, []
        if args.policy == "teacher":
            if pair is None or pair[1] is None:
                raise SystemExit("the teacher needs labelled items and their partners")
            from auditor.env.teacher import trajectory

            tr = trajectory(*pair, runnable=runnable)
            env.answer, env.calls, messages = tr["answer"], tr["calls"], tr["messages"]
            env.first_run = {"printed": tr["printed"]}
        else:
            if args.policy == "rules":
                from auditor.env.rules import rules_message

                def policy(msgs):  # reads the code and what it printed; calls no tool
                    return rules_message(case.code, (env.first_run or {}).get("printed") or "")
            else:
                api_key = os.environ.get(args.api_key_env) if args.api_key_env else None

                def policy(msgs):
                    msg = chat(args.endpoint, args.model, msgs, args.temperature, api_key,
                               args.max_tokens)  # fmt: skip
                    usage.append(msg.pop("_usage", None) or {})
                    return msg

            try:
                messages = run_episode(env, policy)
            except Exception as e:  # noqa: BLE001 - a crash ends this episode only
                messages, error = [], f"{type(e).__name__}: {e}"
            if messages and messages[-1]["role"] == "error":  # scored as no answer
                error = messages.pop()["content"]
        prompt_tokens = [u.get("prompt_tokens") for u in usage if u.get("prompt_tokens")]
        rec = {"id": cid, "answer": env.answer, "calls": env.calls, "messages": messages,
               "runnable": runnable, "turns": len(usage),
               "max_prompt_tokens": max(prompt_tokens, default=None),
               "completion_tokens": sum(u.get("completion_tokens") or 0 for u in usage),
               "prompt_tokens_total": sum(prompt_tokens),
               **({"error": error} if error else {})}  # fmt: skip
        if label is not None:
            printed = (env.first_run or {}).get("printed", "")
            s = es.score_episode(env.answer, label, env.calls, printed, case.code, runnable)
            rec["score"] = {**s, "reward": es.reward(s)}
        with lock, out.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        print(cid, (env.answer or {}).get("verdict"), rec.get("score", {}).get("reward"),
              flush=True)  # fmt: skip
        return rec

    with ThreadPoolExecutor(max(1, args.workers)) as ex:
        for rec in ex.map(lambda c: one(*c), todo):
            done[rec["id"]] = rec
    recs = [done[c[0]] for c in cases if c[0] in done]
    summary = summarize(recs)
    out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_type"}, indent=1))


def summarize(recs: list[dict]) -> dict:
    """Aggregate metrics of the scored episodes plus answer validity, calls and token use."""
    scores = [r["score"] for r in recs if "score" in r]
    out: dict = {"episodes": len(recs), "scored": len(scores)}
    if scores:
        out.update(aggregate(scores))
        out["mean_calls"] = sum(s["n_calls"] for s in scores) / len(scores)
        out["mean_reward"] = sum(s["reward"] for s in scores) / len(scores)
    out["answered"] = sum(r["answer"] is not None for r in recs)
    out["errors"] = sum("error" in r for r in recs)
    toks = sorted(r["max_prompt_tokens"] for r in recs if r.get("max_prompt_tokens"))
    if toks:
        p95 = toks[int(0.95 * (len(toks) - 1))]
        out["prompt_tokens"] = {"p50": toks[len(toks) // 2], "p95": p95, "max": toks[-1]}
    return out


if __name__ == "__main__":
    main()
