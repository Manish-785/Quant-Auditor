#!/usr/bin/env bash
#SBATCH --job-name=qa-sft
#SBATCH --partition=sparks
#SBATCH --exclude=fluteteg[01-04]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j.out

# Quant-Auditor v7 SFT training launcher (DGX Spark GB10, aarch64, sparks partition)
# Submit via:  sbatch run_sft.sh
# NOTE: #SBATCH lines must stay directly under the shebang; sbatch stops parsing
#       them at the first executable command.

set -euo pipefail

WORKDIR="${WORKDIR:-$HOME/quant-auditor/training/cluster}"  # the training/cluster folder on the cluster
cd "$WORKDIR"

# ~/.local holds x86 packages (numpy etc.) that break ARM Python.
export PYTHONNOUSERSITE=1
unset PYTHONPATH

echo "=== Job started on $(hostname) [$(uname -m)] at $(date) ==="
nvidia-smi || true

# ── Environment ─────────────────────────────────────────────────
if [ "$(uname -m)" = "aarch64" ]; then
  # Spark GB10: venv layered on neb-arm (ARM torch+cu130 that works on GB10)
  BASE_PY="$HOME/.conda/envs/neb-arm/bin/python"
  VENV="$HOME/.venvs/qa-sft-v7-arm"
  if [ ! -x "$VENV/bin/python" ]; then
    echo ">> Creating venv $VENV on top of neb-arm ..."
    "$BASE_PY" -m venv --system-site-packages "$VENV"
    "$VENV/bin/python" -m pip install --upgrade pip
    "$VENV/bin/python" -m pip install \
        "transformers>=4.40.0" "peft>=0.10.0" "trl>=0.8.6" "datasets>=2.18.0" \
        "accelerate>=0.29.0" "bitsandbytes>=0.45.0"
  fi
else
  # x86 workstations (violinteg RTX 5090 / pianoteg RTX 4090): torch cu128, prebuilt on login node
  VENV="$HOME/.venvs/qa-sft-x86"
  if [ ! -x "$VENV/bin/python" ]; then
    echo "ERROR: $VENV missing; build it on the login node first." >&2
    exit 1
  fi
fi
echo ">> Using venv $VENV"
PY="$VENV/bin/python"

echo "=== Python: $($PY --version) on $(uname -m) ==="
$PY -c "import torch; print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| device:', torch.cuda.get_device_name(0))"
$PY -c "import transformers, peft, trl, bitsandbytes; print('transformers', transformers.__version__, '| peft', peft.__version__, '| trl', trl.__version__, '| bnb', bitsandbytes.__version__)"

# ── Unpack dataset (if needed) ──────────────────────────────────
if [ ! -d "./data" ] && [ -f "./qa-auditor-traj-data.zip" ]; then
  echo "Unpacking qa-auditor-traj-data.zip ..."
  unzip -q qa-auditor-traj-data.zip -d ./data
fi

# ── Training ────────────────────────────────────────────────────
echo ""
echo "=== Starting SFT Training at $(date) ==="

# train_sft.py resumes from the newest ./ckpt/checkpoint-* by itself, so a transient
# GPU error (job 238463 hit CUBLAS_STATUS_INTERNAL_ERROR at step 34) costs at most
# 25 steps. Retry up to 3 times before giving up.
for attempt in 1 2 3; do
  echo ">> Training attempt $attempt at $(date)"
  if $PY -u train_sft.py \
      --data "./data" \
      --model "Qwen/Qwen3-4B-Instruct-2507" \
      --out "./auditor-lora" \
      --epochs 2 \
      --lr 2e-4 \
      --grad-accum 16 \
      --max-len 8192; then
    break
  fi
  if [ "$attempt" = 3 ]; then echo "ERROR: training failed 3 times" >&2; exit 1; fi
  echo ">> Attempt $attempt failed; resuming from the latest checkpoint in 30 s"
  sleep 30
done

echo ""
echo "=== Training finished at $(date) ==="

for f in ./auditor-lora.zip sft_report.json; do
  [ -f "$f" ] && echo "Artefact ready: $f ($(du -h "$f" | cut -f1))" || echo "(missing) $f"
done
