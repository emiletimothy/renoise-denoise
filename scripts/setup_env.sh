#!/bin/bash
# Language environment (Python 3.8, transformers 4.38). The venv lives under
# $RD_SCRATCH (see scripts/env.sh) and .venv is a symlink to it.
set -e
source "$(dirname "$0")/env.sh"

VENV="$RD_SCRATCH/rd_venv"
if [ ! -d "$VENV" ]; then
  "$PY38" -m venv "$VENV"
  ln -sfn "$VENV" .venv
  source .venv/bin/activate
  pip install -q -U pip
  pip install -q -r requirements.txt
else
  ln -sfn "$VENV" .venv
  source .venv/bin/activate
fi

echo "env ready"
