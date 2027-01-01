#!/usr/bin/env bash
# Create the Python environment in env/ with the newest versions of the packages.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ENV_DIR:-$PWD/env}
CONDA=${CONDA:-$HOME/miniconda3/bin/conda}
[ -x "$ENV_DIR/bin/python" ] || "$CONDA" create -y -q -p "$ENV_DIR" python=3.12
"$ENV_DIR/bin/python" -m pip install -q --no-cache-dir -r requirements.txt
"$ENV_DIR/bin/python" -c 'import torch; print("PyTorch", torch.__version__, "GPU:", torch.cuda.is_available())'
