#!/usr/bin/env bash
#SBATCH --job-name=qa-pipeline
#SBATCH --partition=sparks
#SBATCH --exclude=fluteteg[01-04]
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=20
#SBATCH --mem=110G
#SBATCH --time=2-00:00:00
#SBATCH --output=pipeline_%j.log

# Quant-Auditor v7: SFT -> eval (gate) -> GRPO -> eval of GRPO, all in ONE allocation so the
# node is never released between stages (sparks nodes are allocated exclusively).
# Each stage is the stand-alone launcher run with bash; a failing stage stops the pipeline.
#   sbatch run_pipeline.sh   (flags below go in ./pipeline.env, not the sbatch environment)
#   SKIP_SFT=1 sbatch run_pipeline.sh        # adapter already in ./auditor-lora
#   SKIP_SFT=1 SKIP_EVAL=1 FORCE=1 sbatch run_pipeline.sh   # GRPO + its eval only (gate overridden)
#   MAX_HOURS=14 (default here) caps GRPO wall time so the whole chain fits in ~1 day.

set -euo pipefail
cd "${WORKDIR:-$HOME/quant-auditor/training/cluster}"  # the training/cluster folder on the cluster

# This cluster's cli_filter.lua forces sbatch --export=NONE, so environment variables given
# to sbatch never reach the job. Put settings in ./pipeline.env instead (sourced and exported).
if [ -f ./pipeline.env ]; then set -a; . ./pipeline.env; set +a; echo ">> pipeline.env:"; cat ./pipeline.env; fi

# Spark env for the python steps run directly here (select_ckpt_v8.py, score_split_v8.py)
export PYTHONNOUSERSITE=1; unset PYTHONPATH
export PATH="$HOME/.venvs/qa-sft-v7-arm/bin:$HOME/.venvs/uv-arm/bin:$PATH"
export VLLM_USE_FLASHINFER_SAMPLER=0

stage() { echo; echo "################ $1  ($(date)) ################"; }

if [ -z "${SKIP_SFT:-}" ]; then
  stage "1/4 SFT (resumes from ./ckpt)"
  bash run_sft.sh
fi
[ -f ./auditor-lora/adapter_model.safetensors ] || { echo "ERROR: no ./auditor-lora after SFT" >&2; exit 1; }

if [ -z "${SKIP_EVAL:-}" ]; then
  stage "2/4 Evaluation of SFT v7 -> ./sft-v7-eval (+ gate.json)"
  bash run_eval.sh
fi

stage "3/4 GRPO (gated on ./sft-v7-eval/gate.json)"
MAX_HOURS="${MAX_HOURS:-14}" bash run_grpo.sh

EVAL_ADAPTER="${OUT:-./grpo-v7-out}/auditor-lora"
if [ -n "${SELECT_V8:-}" ]; then
  stage "3b Checkpoint selection on the v8 VALIDATION notebooks (never the test side)"
  python select_ckpt_v8.py --out "${OUT}" --init ./auditor-lora --every "${SAVE_EVERY:-5}"
  EVAL_ADAPTER="${OUT}/selected-lora"
fi

stage "4/4 Evaluation of GRPO (${EVAL_ADAPTER}) -> ${EVAL_OUT:-./grpo-v7-eval} (compared with SFT v7)"
RUNS="${EVAL_OUT:-./grpo-v7-eval}" ADAPTERS="sft=${EVAL_ADAPTER}" COMPARE=./sft-v7-eval bash run_eval.sh

if [ -n "${SELECT_V8:-}" ]; then
  stage "5 v8 split: test side (41 notebooks, repos never trained on)"
  mkdir -p results_v8
  python score_split_v8.py --side test --out results_v8/test.json \
      --model "SFT v7=sft-v7-eval/sft_" --model "GRPO v7b=grpo-v7b-eval/sft_" \
      --model "GRPO v8=${EVAL_OUT}/sft_"
fi

stage "Pipeline finished"
