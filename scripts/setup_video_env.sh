#!/bin/bash
# Video env on Phoenix: LTX-Video needs python >=3.10, so a SECOND venv
# (the LLaDA env is py3.8). Uses the spack python 3.11.9 via login-shell
# module load.
set -e
cd "$(dirname "$0")/.."

VENV=/storage/scratch1/2/eanand6/ofm_video_venv
if [ ! -d "$VENV" ]; then
  bash -l -c "module load python/3.11.9; python3 -m venv $VENV"
  ln -sfn "$VENV" .venv-video
  source .venv-video/bin/activate
  pip install -q -U pip
  pip install -q -r requirements-video.txt
  pip install -q -e external_LTX-Video
else
  source .venv-video/bin/activate
fi

export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
echo "video env ready"
