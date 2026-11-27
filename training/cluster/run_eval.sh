#!/usr/bin/env bash
# Quant-Auditor evaluation launcher (v7_negatives_plan.md steps 4-5; one GPU for vLLM, the
# tools run on the CPUs), followed by v7_report.py (the plan's checks and the GRPO gate).
# Usage:
#   sbatch run_eval.sh                     # SFT v7 (./auditor-lora) -> ./sft-v7-eval + gate.json
#   RUNS=./grpo-v7-eval ADAPTERS=sft=./grpo-v7-out/auditor-lora COMPARE=./sft-v7-eval sbatch run_eval.sh
#   SUITES=smoke,neg_val RUNS=./check bash run_eval.sh     # quick check first
#   WITH_BASE=1 ...                        # also the untrained model (the plan: RUN_BASE = False)

#SBATCH --job-name=qa-eval
#SBATCH --output=eval_%j.log
#SBATCH --error=eval_%j.err
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --partition=sparks
#SBATCH --exclude=fluteteg[01-04]
#SBATCH --mem=100G
#SBATCH --time=12:00:00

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

RUNS="${RUNS:-./sft-v7-eval}"
ADAPTERS="${ADAPTERS:-sft=./auditor-lora}"
ARGS=()
for a in ${ADAPTERS}; do ARGS+=(--adapter "$a"); done
[ -n "${WITH_BASE:-}" ] && ARGS+=(--with-base)
[ -n "${SUITES:-}" ] && ARGS+=(--suites "${SUITES}")

python eval_auditor.py "${ARGS[@]}" \
    --pairs-per-type "${PAIRS_PER_TYPE:-6}" \
    --workers "${WORKERS:-${SLURM_CPUS_PER_TASK:-8}}" \
    --runs "${RUNS}" \
    --gpu "${VLLM_GPU:-0}" \
    --gpu-util "${GPU_UTIL:-0.45}"

# the plan's checks: for SFT v7 also the GRPO gate (gate.json), for GRPO v7 the comparison
if [ -n "${COMPARE:-}" ]; then
    python v7_report.py --runs "${RUNS}" --compare "${COMPARE}" --no-gate
else
    python v7_report.py --runs "${RUNS}"
fi
