#!/bin/bash -l
# setup_env.sh — create a conda environment for SFT on an ARM (aarch64) DGX Spark node.
# Run via:     sbatch run_sft.sh   (it calls this internally if the env is missing)

ENV_NAME="${SFT_ENV:-qa-sft-v7}"

echo "=== Setting up conda environment '${ENV_NAME}' on $(hostname) [$(uname -m)] ==="

module purge
module load miniconda
conda activate base

# Create (or reuse) env only if it doesn't already exist
if ! conda env list | grep -qw "$ENV_NAME"; then
  echo "[1/3] Creating '${ENV_NAME}' with Python 3.12 ..."
  conda create -y -n "$ENV_NAME" python=3.12 numpy scipy 2>&1 | tail -5

  echo "[2/3] Installing PyTorch (cu128, aarch64) ..."
  conda run -n "$ENV_NAME" \
    pip install torch --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -5

  echo "[3/3] Installing training dependencies ..."
  conda run -n "$ENV_NAME" \
    pip install transformers peft datasets accelerate bitsandbytes trl scipy 2>&1 | tail -5

  echo "=== Environment ready ==="
else
  echo "Environment '${ENV_NAME}' already exists — reusing."
fi