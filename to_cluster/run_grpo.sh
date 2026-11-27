#!/usr/bin/env bash
# Quant-Auditor GRPO launcher (v7_negatives_plan.md step 5): vLLM rollouts on one GPU,
# training on the other. Starts only if the SFT v7 evaluation passed the gate
# (./sft-v7-eval/gate.json from run_eval.sh); FORCE=1 overrides.
# Usage:
#   sbatch run_grpo.sh                     # from ./auditor-lora (SFT v7) into ./grpo-v7-out, 54 steps as v6
#   ONE_GPU=1 sbatch --gres=gpu:1 run_grpo.sh   # one large GPU (>= 40 GB) for both
# Re-submitting the same command resumes from the last logged step in ./grpo-v7-out.
# Then: RUNS=./grpo-v7-eval ADAPTERS=sft=./grpo-v7-out/auditor-lora COMPARE=./sft-v7-eval sbatch run_eval.sh

#SBATCH --job-name=qa-grpo
#SBATCH --output=grpo_%j.log
#SBATCH --error=grpo_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --partition=sparks
#SBATCH --exclude=fluteteg[01-04]
#SBATCH --mem=110G
#SBATCH --time=24:00:00

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname "$0")}"

# ── Spark (GB10, aarch64) environment ───────────────────────────
# ~/.local holds x86 packages that break ARM Python; the trainer/driver venv and uv are ARM builds.
export PYTHONNOUSERSITE=1
unset PYTHONPATH
if [ "$(uname -m)" != "aarch64" ]; then
    echo "ERROR: ./envs are ARM builds; run on the sparks partition." >&2; exit 1
fi
export PATH="$HOME/.venvs/qa-sft-v7-arm/bin:$HOME/.venvs/uv-arm/bin:$PATH"
# GB10 (sm_121) has no prebuilt FlashInfer sampling kernel and the nodes lack ninja/nvcc to JIT one.
export VLLM_USE_FLASHINFER_SAMPLER=0
echo "python: $(command -v python)"

echo "=== Environment Info ==="
echo "Host: $(hostname)  Date: $(date)"
command -v nvidia-smi &> /dev/null && nvidia-smi

if [ ! -d ./bundle ] && [ -f ./bundle.zip ]; then
    unzip -q bundle.zip -d ./bundle
fi
if [ ! -d ./auditor-lora ] && [ -f ./auditor-lora.zip ]; then
    unzip -q auditor-lora.zip -d ./auditor-lora
fi
[ -x ./envs/vllm/bin/vllm ] || bash setup_envs.sh

# SLURM renumbers the job's GPUs from 0
if [ "${ONE_GPU:-1}" = 1 ]; then GPUS=(--vllm-gpu 0 --train-gpu 0); else GPUS=(--vllm-gpu 1 --train-gpu 0); fi
EXTRA=()
[ -n "${BF16:-}" ] && EXTRA+=(--bf16)
[ -n "${FORCE:-}" ] && EXTRA+=(--force)

python train_grpo.py \
    --init-adapter "${INIT_ADAPTER:-./auditor-lora}" \
    --out "${OUT:-./grpo-v7-out}" \
    --gate "${GATE:-./sft-v7-eval/gate.json}" \
    --steps "${STEPS:-54}" \
    --max-hours "${MAX_HOURS:-22}" \
    --pairs "${PAIRS:-4}" \
    --group "${GROUP:-4}" \
    --lr "${LR:-5e-6}" \
    --beta "${BETA:-0.0}" \
    --call-cost "${CALL_COST:-0.0}" \
    --code-only-share "${CODE_ONLY_SHARE:-0.4}" \
    --miss-penalty "${MISS_PENALTY:-0.0}" \
    --real-items "${REAL_ITEMS:-}" \
    --real-per-step "${REAL_PER_STEP:-4}" \
    --save-every "${SAVE_EVERY:-10}" \
    --neg-every "${NEG_EVERY:-5}" \
    --train-negatives "${TRAIN_NEG:-50}" \
    --neg-per-step "${NEG_PER_STEP:-1}" \
    --workers "${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}" \
    "${GPUS[@]}" ${EXTRA[@]+"${EXTRA[@]}"}
