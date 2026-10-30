#!/bin/bash
# Environment setup on Phoenix. NOTE: home dir quota is 20GB — the venv lives
# on scratch and .venv is a symlink to it.
set -e
cd "$(dirname "$0")/.."

VENV=/storage/scratch1/2/eanand6/ofm_venv
module load python/3.11.9 python-venv/1.0
if [ ! -d "$VENV" ]; then
  python3 -m venv "$VENV"
  ln -sfn "$VENV" .venv
  source .venv/bin/activate
  pip install -q -U pip
  pip install -q -r requirements.txt
else
  ln -sfn "$VENV" .venv
  source .venv/bin/activate
fi

export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
mkdir -p "$HF_HOME"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_XET=1
echo "env ready"
