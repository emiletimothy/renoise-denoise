#!/bin/bash
# Video environment: LTX-Video needs Python >= 3.10, so it gets its own venv
# (the language env is Python 3.8).
set -e
source "$(dirname "$0")/env.sh"

VENV="$RD_SCRATCH/rd_video_venv"
if [ ! -d "$VENV" ]; then
  "$PY311" -m venv "$VENV"
  ln -sfn "$VENV" .venv-video
  source .venv-video/bin/activate
  pip install -q -U pip
  pip install -q -r requirements-video.txt
  pip install -q -e external_LTX-Video
else
  ln -sfn "$VENV" .venv-video
  source .venv-video/bin/activate
fi

echo "video env ready"
