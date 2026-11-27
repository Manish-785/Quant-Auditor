#!/usr/bin/env bash
# Two extra Python environments for evaluation and GRPO (run once on the cluster):
#   envs/tools : the tools that run the backtest code, at the library versions the items were
#                generated with (bundle/requirements-tools.txt; Python 3.13)
#   envs/vllm  : the model server (Python 3.12)
# The trainer (GRPO) uses the same environment as SFT (requirements.txt).
#
#   bash setup_envs.sh                 # VLLM_VERSION=0.31.0 by default (the version tested on T4)
#   VLLM_VERSION=0.11.0 bash setup_envs.sh
set -euo pipefail
cd "$(dirname "$0")"

VLLM_VERSION="${VLLM_VERSION:-0.31.0}"
ENVS="${ENVS:-./envs}"

if [ ! -d ./bundle ] && [ -f ./bundle.zip ]; then
    echo "Unpacking bundle.zip into ./bundle..."
    unzip -q bundle.zip -d ./bundle
fi
[ -f ./bundle/requirements-tools.txt ] || { echo "no ./bundle: run pack_bundle.py locally first"; exit 1; }

command -v uv >/dev/null || pip install -q uv
# a managed Python, not the cluster's (whose site packages or modules could leak in)
uv venv --python 3.13 --python-preference only-managed "${ENVS}/tools"
uv pip install --python "${ENVS}/tools/bin/python" -r ./bundle/requirements-tools.txt
uv venv --python 3.12 --python-preference only-managed "${ENVS}/vllm"
uv pip install --python "${ENVS}/vllm/bin/python" "vllm==${VLLM_VERSION}"

"${ENVS}/tools/bin/python" -c "import numpy as n, pandas as p, sklearn as s; print('tools:', n.__version__, p.__version__, s.__version__)"
"${ENVS}/vllm/bin/python" -c "import vllm; print('vllm', vllm.__version__)"
echo "environments ready in ${ENVS}"
