# Quant-Auditor v7 — Cluster Package (SFT, Evaluation, GRPO)

This directory contains everything required to run **Step 3: Supervised Fine-Tuning (SFT)**, **Step 4: Evaluation** and **Step 5: GRPO** of Quant-Auditor v7 on an external GPU cluster or remote machine. Sections 1–6 cover SFT; sections 7–9 cover evaluation and GRPO.

---

## 1. Directory Structure

```text
training/cluster/
├── data/
│   ├── train.jsonl             # 1,184 episodes (910 template + 274 negatives)
│   ├── val.jsonl               # 140 episodes (108 template + 32 negatives)
│   ├── tools.json              # Tool schemas (submit_audit, truncation_test, etc.)
│   ├── card.json               # Dataset metadata, source, and split counts
│   ├── multiturn.py            # Tokenizer & assistant-only loss masking module
│   └── README.md               # Dataset spec
├── qa-auditor-traj-data.zip    # Pre-packaged dataset archive (1.2 MB)
├── train_sft.py                # Standalone training script (converted from sft.ipynb)
├── run_sft.sh                  # Bash / Slurm execution script
├── requirements.txt            # Python dependencies (SFT and the GRPO trainer)
├── pack_bundle.py              # LOCAL: builds bundle/ (code, price caches, items, notebooks)
├── setup_envs.sh               # cluster: envs/tools (pinned libs) and envs/vllm
├── cluster_common.py           # shared helpers (vLLM server, runtime LoRA loading)
├── eval_auditor.py, run_eval.sh  # Step 4: evaluation (port of kaggle/baseline/baseline.ipynb)
├── v7_report.py                # v7_negatives_plan.md checks + the GRPO gate (gate.json)
├── train_grpo.py, run_grpo.sh    # Step 5: GRPO (port of kaggle/grpo/grpo.ipynb), gated
└── README.md                   # This instruction guide
```

---

## 2. Hardware & Environment Requirements

* **GPU**: 1x NVIDIA GPU with at least 16 GB VRAM (e.g. Tesla T4, V100, A10G, A100, RTX 3090, RTX 4090).
* **RAM**: 16 GB+ system memory.
* **Storage**: ~15 GB free disk space (base model + checkpoints + adapter).
* **Python**: 3.10+ (PyTorch 2.2+ with CUDA support).

---

## 3. Installation

### Option A: Standard PyTorch / Hugging Face Setup
```bash
python -m venv venv
source venv/bin/activate
pip install --upgrade pip

# Install PyTorch matching your system CUDA (e.g., CUDA 12.1):
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Install training dependencies:
pip install -r requirements.txt
```

### Option B: High-Speed Training with Unsloth (Optional, ~2x faster)
If Unsloth is supported on your CUDA/PyTorch environment, install it:
```bash
pip install "unsloth[cu121-torch220] @ git+https://github.com/unslothai/unsloth.git"
```
*Note: `train_sft.py` auto-detects whether Unsloth is present. If not found, it automatically falls back to standard Hugging Face PEFT + BitsAndBytes (NF4).*

---

## 4. Running the Training Job

### Direct Execution
```bash
python train_sft.py \
    --data ./data \
    --model Qwen/Qwen3-4B-Instruct-2507 \
    --out ./auditor-lora \
    --epochs 2 \
    --lr 2e-4 \
    --grad-accum 16 \
    --max-len 8192
```

### Local Base Model Weights (Offline Cluster)
If the cluster does not have internet access, copy the base model folder to the cluster and point `--model` to it:
```bash
python train_sft.py \
    --data ./data \
    --model /path/to/local/Qwen3-4B-Instruct-2507 \
    --out ./auditor-lora
```

### Using SLURM / Bash Script
```bash
# Direct bash
bash run_sft.sh

# Or submit via SLURM scheduler
sbatch run_sft.sh
```

---

## 5. Verification During Training

1. **Check Split Counts**:
   The first lines of console output **must** display the updated v7 trajectory episode counts:
   ```text
   Train split tokens: {"episodes": 1184, "kept": 1184, "dropped": 0, ...}
   Val split tokens:   {"episodes": 140, "kept": 140, "dropped": 0, ...}
   ```
   Ensure `"kept"` is $\ge 98\%$ of `"episodes"`.

2. **Hyperparameters (matching v6 exactly)**:
   * LoRA rank $r = 16$, alpha $= 16$, dropout $= 0.0$
   * Target modules: `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`
   * Precision: 4-bit quantization (NF4) with FP16 compute
   * Batch size: 1 per device $\times$ 16 gradient accumulation steps
   * Learning rate: `2e-4` with cosine schedule and 3% warmup
   * Sequence length: 8,192 tokens

---

## 6. Output Artifacts

Upon completion, the following artifacts are generated:
* `auditor-lora/` folder (~130 MB):
  * `adapter_model.safetensors`
  * `adapter_config.json`
  * Tokenizer configuration and vocabulary files
* `auditor-lora.zip`: Compressed archive of the adapter directory.
* `sft_report.json`: Training and validation loss curves, final eval metrics, and timing.

---

## 7. Preparing Evaluation and GRPO

Evaluation and GRPO run the auditor in its environment: the tools execute the backtest code on our price data, so they need the **bundle** (the same content as the Kaggle dataset `qa-auditor-baseline` plus the fundamentals).

1. **Locally**, from the repository root:
   ```bash
   python training/cluster/pack_bundle.py --repos <dir with the cloned notebook repos>
   ```
   This rebuilds the bundle with the current code (`kaggle/baseline/build_dataset.py`), adds the fundamentals (`data/fundamentals/fundamentals_xbrl.csv.gz`, `data/cache/prices/fundamentals-v1.parquet`), the v7 negatives (`data/auditor/neg-v1/items.jsonl`) and the real-notebook labels (`data/real/audited_v2.csv`, `audited29_recheck.csv`), and writes `training/cluster/bundle/` and `training/cluster/bundle.zip` (~120 MB). Without `--repos` the real notebooks are left out (the synthetic suites still run); `--skip-build` reuses the last Kaggle build as it is.
2. Copy `bundle.zip` (and, if SFT ran elsewhere, `auditor-lora.zip`) into this folder on the cluster.
3. **On the cluster**, once (needs internet for `uv` and PyPI):
   ```bash
   bash setup_envs.sh            # envs/tools (Python 3.13, pinned) + envs/vllm (Python 3.12)
   ```
   `VLLM_VERSION` defaults to 0.31.0 (the version tested on the T4); a newer one is fine on Ampere/Hopper GPUs. The GRPO trainer runs in the SFT environment (`requirements.txt`).

The run scripts unpack `bundle.zip` / `auditor-lora.zip` and call `setup_envs.sh` themselves if needed.

## 8. Evaluation of SFT v7 (plan step 4)

Follows `v7_negatives_plan.md` step 4. One GPU runs vLLM and the tools run on the CPUs (more CPUs = more episodes in parallel). The untrained model is not run (`RUN_BASE = False`; `WITH_BASE=1` adds it).

```bash
SUITES=smoke,neg_val RUNS=./check bash run_eval.sh   # quick check first (minutes)
sbatch run_eval.sh                                    # SFT v7 (./auditor-lora) -> ./sft-v7-eval, then v7_report.py
```

| Suite (default: all but `real`) | What it runs |
|---|---|
| `smoke` | 2 episodes |
| `test_tools`, `test_code_only` | 6 test pairs per flaw combination, both items: 108 episodes each, with tools / code only |
| `fund`, `fund_pl` | held-out fundamental template; all 20 held-out `PUBLICATION_LAG` pairs |
| `audited` | the 29 hand-audited notebooks, code only (+ `scripts/score_real_audit.py`) |
| `real2` | the 92 newly labelled notebooks, code only, plus the rules baseline |
| `neg_val` | **new:** the 32 held-out v7 negatives (`neg-v1` val split, never trained on: 20 that do not trade, 12 clean backtests), code only, in exactly the form SFT saw; every right answer is clean |
| `real` | real development notebooks, unlabelled (optional) |

After the runs, `v7_report.py` prints and saves (`sft-v7-eval/v7_report.md`, `.json`) what the plan says to look for:

* **real notebooks:** micro F1 and **precision** on all 121 and on the 80 that trade, scored with `scripts/real_table.py`'s own functions, next to GRPO v6 (32% / 27%) and the untrained model (43% / 41%);
* **notebooks flagged among the 41 that do not trade** (v6: 34 of 38 in the new set);
* **held-out negatives flagged**, by kind and by flaw type named;
* **synthetic test:** accuracy, false alarms, detection next to v6 (89% / 6% / 83%).

It also writes **`sft-v7-eval/gate.json`**, the plan's step 5 condition: GRPO only if real-notebook precision on all 121 is above v6's 27% **and** the synthetic test with tools has not collapsed (accuracy ≥ 84%, detection ≥ 73%, false alarms ≤ 15%; flags `--min-accuracy`, `--min-detection`, `--max-false-alarm`). If detection dropped a lot, the plan's remedy is fewer negatives (150 instead of 300) and SFT again.

Bring results home: unzip `sft-v7-eval.zip` into `runs/kaggle-sft-v7-eval/`. That is the folder name the plan's table rows use (`("SFT v7 (negatives)", "kaggle-sft-v7-eval/sft_", ...)` in `scripts/real_table.py`, `("kaggle-sft-v7-eval", "sft_", ...)` in `scripts/results_table.py`), so the adapter is named `sft` (the default).

## 9. GRPO v7 (plan step 5)

`run_grpo.sh` **refuses to start unless `sft-v7-eval/gate.json` passed** (`FORCE=1` overrides; the plan says to stop and report if SFT v7 does not help). Otherwise it runs exactly as for v6: the same settings, the template pairs only, starting from the SFT v7 adapter, for v6's 54 steps (`STEPS`). It uses two GPUs by default: vLLM serves the policy on one, and the trainer (4-bit base + the LoRA) updates it on the other. After each step the new adapter is loaded into vLLM.

```bash
sbatch run_grpo.sh                                  # ./auditor-lora -> ./grpo-v7-out, 54 steps
ONE_GPU=1 sbatch --gres=gpu:1 run_grpo.sh           # one GPU with >= 40 GB for both (vLLM takes 40%)
BF16=1 sbatch run_grpo.sh                           # bf16 compute on A100/H100
```

* **Over-flagging watch (new):** the GRPO pairs never show code that does not trade, so before the first step and every `NEG_EVERY` (5) steps the served adapter audits the 32 held-out negatives. The share it flags goes into `grpo_log.jsonl` (`neg_false_alarm`) and `neg_checks.jsonl`. If it climbs above the SFT adapter's value (the first check), GRPO is bringing the over-flagging back.
* **Knobs** (environment variables → `train_grpo.py` flags): `PAIRS` (4) × 2 items × `GROUP` (4) = 32 episodes a step, `LR` (5e-6), `BETA` (0), `CALL_COST` (0), `STEPS` (54), `MAX_HOURS` (22), `WORKERS`, `INIT_ADAPTER`, `OUT`, `GATE`.
* **Resume:** submit the same command again. With `grpo-v7-out/grpo_log.jsonl` present it continues from the last logged step's adapter **and optimizer state**.
* **Output** (`grpo-v7-out/`): `auditor-lora/` + `auditor-lora.zip` (final adapter), `grpo_log.jsonl`, `neg_checks.jsonl`, `rollouts/`, `adapters/step-NNN` (every 10th step and the last two), `vllm.log`.

Then evaluate the GRPO output the same way, compared with SFT v7 (the plan: does GRPO bring the over-flagging back?):

```bash
RUNS=./grpo-v7-eval ADAPTERS=sft=./grpo-v7-out/auditor-lora COMPARE=./sft-v7-eval sbatch run_eval.sh
```

Unzip `grpo-v7-eval.zip` into `runs/kaggle-grpo-v7-eval/`. Then do step 6 (tables, `the design notes`) locally.
