"""What the evaluation and GRPO scripts share: paths, a clean subprocess environment, the
vLLM server and its runtime LoRA endpoints. Standard library only."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen3-4B-Instruct-2507"

# variables of the calling environment (a venv, conda, module PYTHONPATH) that would leak into
# the tools' and vLLM's own interpreters
CLEAN_ENV = {k: v for k, v in os.environ.items()
             if not k.startswith(("PYTHON", "VIRTUAL_ENV", "UV_", "PIP_", "CONDA"))}  # fmt: skip


def sh(cmd: str, env: dict | None = None) -> None:
    print(">", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, env=env or CLEAN_ENV)


def bundle_dir(path: str | None) -> Path:
    b = Path(path) if path else HERE / "bundle"
    if not (b / "repo" / "scripts" / "run_agent.py").exists():
        raise SystemExit(f"no bundle at {b} (pack_bundle.py locally, then copy it here)")
    return b.resolve()


def work_copy(bundle: Path, work: Path) -> Path:
    """A writable copy of the bundle's repo (the tools build a price store inside it),
    refreshed from the bundle on every run so a new bundle's code and items are used (files the
    tools generated inside it are kept)."""
    shutil.copytree(bundle / "repo", work, dirs_exist_ok=True)
    return work.resolve()


def have_fundamentals(work: Path) -> bool:
    return ((work / "data/fundamentals/fundamentals_xbrl.csv.gz").exists()
            and (work / "data/cache/prices/fundamentals-v1.parquet").exists())  # fmt: skip


NEGATIVES = "data/auditor/neg-v1/items.jsonl"


def neg_split(item_id: str) -> str:
    """The split ``scripts/build_traj_v7.py`` put a negative in (10% val by crc32 of its id)."""
    import zlib

    return "val" if zlib.crc32(item_id.encode("utf-8")) % 10 == 0 else "train"


def negative_notebooks(work: Path, split: str = "val") -> Path | None:
    """The v7 negatives of ``split`` (v7_negatives_plan.md: code that does not trade, or clean
    backtests unlike our templates; the right answer is always clean) as one-cell notebooks,
    each in its own folder named by its id, so ``scripts/run_agent.py --notebook-list ...
    --code-only`` audits them exactly as the SFT episodes showed them (same user message).
    Returns the list file, or None when the bundle has no negatives. The val split was never
    trained on: a held-out false-alarm check."""
    src = work / NEGATIVES
    if not src.exists():
        return None
    items = [json.loads(ln) for ln in src.read_text(encoding="utf-8").splitlines() if ln.strip()]
    root = work / "negatives" / split
    paths = []
    for it in items:
        if neg_split(it["id"]) != split:
            continue
        nb = {"nbformat": 4, "nbformat_minor": 5, "metadata": {},
              "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None,
                         "outputs": [], "source": it["code"]}]}  # fmt: skip
        p = root / it["id"].replace(":", "__") / "code.ipynb"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(nb), encoding="utf-8")
        paths.append(p)
    lst = root / "list.txt"
    lst.write_text("".join(f"{p}\n" for p in paths), encoding="utf-8")
    return lst


def negatives_summary(run: Path) -> dict:
    """False alarms on a run over the negatives: every one should be judged clean."""
    recs = [json.loads(ln) for ln in run.read_text(encoding="utf-8").splitlines() if ln.strip()]
    by_kind: dict[str, list[int]] = {}
    types: dict[str, int] = {}
    flagged = answered = 0
    for r in recs:
        ans = r.get("answer") or {}
        kind = Path(str(r["id"]).replace("\\", "/")).parent.name.split("__")[1]
        bad = ans.get("verdict") not in (None, "clean")
        answered += bool(ans.get("verdict"))
        flagged += bad
        by_kind.setdefault(kind, [0, 0])
        by_kind[kind][0] += bad
        by_kind[kind][1] += 1
        for f in ans.get("findings") or []:
            if isinstance(f, dict) and f.get("flaw_type"):
                types[f["flaw_type"]] = types.get(f["flaw_type"], 0) + 1
    n = len(recs)
    return {"episodes": n, "answered": answered, "flagged": flagged,
            "false_alarm_rate": round(flagged / n, 4) if n else None,
            "flagged_by_kind": {k: f"{a}/{b}" for k, (a, b) in sorted(by_kind.items())},
            "flaw_types_named": types}  # fmt: skip


def lora_rank(adapter: Path | None) -> int:
    if adapter is None:
        return 0
    return int(json.loads((adapter / "adapter_config.json").read_text())["r"])


def start_vllm(
    vllm_bin: str,
    log_path: Path,
    gpu: str,
    port: int,
    max_model_len: int,
    gpu_util: float,
    dtype: str = "half",
    model: str = MODEL,
    loras: dict[str, Path] | None = None,
    max_loras: int = 1,
    rank: int = 0,
    runtime_lora: bool = False,
    timeout: float = 1800,
) -> subprocess.Popen:
    """``vllm serve`` with tool calling (hermes parser, as on Kaggle) on ``gpu``; waits until
    it answers. ``loras``: served name -> adapter folder."""
    cmd = [vllm_bin, "serve", model, "--dtype", dtype, "--max-model-len", str(max_model_len),
           "--gpu-memory-utilization", str(gpu_util), "--enable-auto-tool-choice",
           "--tool-call-parser", "hermes", "--port", str(port)]  # fmt: skip
    if loras or runtime_lora:
        cmd += ["--enable-lora", "--max-loras", str(max_loras),
                "--max-lora-rank", str(max(rank, 8))]  # fmt: skip
        if loras:
            cmd += ["--lora-modules", *[f"{n}={p}" for n, p in loras.items()]]
    env = {**CLEAN_ENV, "CUDA_VISIBLE_DEVICES": gpu}
    if runtime_lora:
        env["VLLM_ALLOW_RUNTIME_LORA_UPDATING"] = "True"
    print(">", " ".join(cmd), f"(GPU {gpu})", flush=True)
    log = open(log_path, "w")
    server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    t0 = time.time()
    while True:
        try:
            urllib.request.urlopen(f"http://localhost:{port}/v1/models", timeout=5)
            break
        except Exception as err:
            if server.poll() is not None or time.time() - t0 > timeout:
                print(log_path.read_text()[-5000:])
                server.kill()
                raise SystemExit("vLLM did not start (see the log above)") from err
            time.sleep(10)
    print(f"server up after {time.time() - t0:.0f}s", flush=True)
    return server


def lora(port: int, action: str, name: str, path: Path | None = None) -> str:
    """Load or unload an adapter in the running server (``action``: load / unload)."""
    body = {"lora_name": name, **({"lora_path": str(path)} if path else {})}
    req = urllib.request.Request(f"http://localhost:{port}/v1/{action}_lora_adapter",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})  # fmt: skip
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode()


def stop(server: subprocess.Popen | None) -> None:
    if server is not None and server.poll() is None:
        server.terminate()
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            server.kill()
