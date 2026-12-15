#!/bin/bash
# state_v0102 = the SCORING env: Arc's `cell-eval` binary (the primary metric pearson_delta) + `arc-state`
# (the STATE CLI, needed to regenerate the teacher's predicted cells via `state tx infer --all-perts`).
# Needs Python 3.11; this box only has 3.10, so uv provides a standalone 3.11 (no root required).
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/_env.sh"   # paths + identity come from config.env, nowhere else
export PIP_CACHE_DIR=$SCD_WORK/pip_cache
export UV_CACHE_DIR=$SCD_WORK/uv_cache
UV=$SCD_WORK/dl-venv/bin/uv
ENV=$SCD_ENVS/state_v0102

echo "### uv + standalone python 3.11 ###"
$SCD_WORK/dl-venv/bin/pip -q install -U uv
"$UV" python install 3.11 2>&1 | tail -2

rm -rf "$ENV"
"$UV" venv --python 3.11 "$ENV" 2>&1 | tail -2

echo "### cell-eval (Arc's scorer) ###"
VIRTUAL_ENV="$ENV" "$UV" pip install cell-eval 2>&1 | tail -3

echo "### torch 2.7.0+cu128 (Blackwell) + anndata/scanpy ###"
VIRTUAL_ENV="$ENV" "$UV" pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128 2>&1 | tail -2
VIRTUAL_ENV="$ENV" "$UV" pip install anndata scanpy 2>&1 | tail -2

echo "### arc-state (the STATE CLI: 'state tx infer') ###"
VIRTUAL_ENV="$ENV" "$UV" pip install arc-state 2>&1 | tail -3

echo "### verify ###"
"$ENV/bin/python" -c "import sys; print('python', sys.version.split()[0])"
"$ENV/bin/python" -c "import torch; print('torch', torch.__version__, 'cuda avail', torch.cuda.is_available())"
echo "-- cell_eval (call as 'python -m cell_eval', NOT the bare binary: host-specific shebang, §2.2 gotcha) --"
"$ENV/bin/python" -m cell_eval --help 2>&1 | head -12
echo "-- state CLI --"
ls -la "$ENV/bin/state" 2>/dev/null || echo "WARN: no state binary"
"$ENV/bin/python" -m state --help 2>&1 | head -8 || true
echo "STATE_BUILD_DONE"
