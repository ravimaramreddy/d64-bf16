#!/bin/bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
cd "$root/h100"
export PATH="/usr/local/cuda/bin:$PATH" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DO_NOT_TRACK=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
unset PYTHONPATH PYTHONOPTIMIZE
test -s runtime/release.json
uv run --offline --no-project --python "$PWD/sserve/bin/python" python -u "$root/sg147.py" install --runtime runtime "$@"
