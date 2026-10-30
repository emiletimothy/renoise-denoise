#!/bin/bash
#SBATCH -J rd_robot
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

# PushT robot demos. Usage:
#   sbatch --export=ALL,ARGS="--ckpt ckpt/pusht.ckpt --out results/r1_demo" scripts/robot_run.sbatch
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching

# bootstrap robot env inside the job (login nodes kill heavy procs).
# python-venv/1.0 gives py3.8 -- needed for gym==0.21.
if [ ! -f /storage/scratch1/2/eanand6/ofm_robot_venv/bin/activate ]; then
  python3 -m venv /storage/scratch1/2/eanand6/ofm_robot_venv
fi
ln -sfn /storage/scratch1/2/eanand6/ofm_robot_venv .venv-robot
source .venv-robot/bin/activate
python -c "import diffusion_policy, pandas, matplotlib" 2>/dev/null || {
  pip install -q "pip<24.1" "setuptools<66" "wheel<0.40"  # gym==0.21 needs old toolchain
  pip install -q -r requirements-robot.txt
  pip install -q -e external_diffusion_policy
}

# checkpoint lives on their data server
mkdir -p ckpt
if [ ! -f ckpt/pusht.ckpt ]; then
  curl -sL -o ckpt/pusht.ckpt \
    "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt"
fi
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy MPLBACKEND=Agg

python -m experiments.${EXP:-r1_pusht_demo} ${ARGS}
