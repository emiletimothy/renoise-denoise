#!/bin/bash
#SBATCH -J pm_video
#SBATCH -A gts-gbrand7
#SBATCH -p cpu-small
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%A_%a.out
# CPU video metrics (CLIP-T + LPIPS) over existing v1/v1n clips, sharded:
#   sbatch --array=0-7 scripts/paper_video_cpu.sbatch
set -e
module load python/3.11.9
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
ln -sfn /storage/scratch1/2/eanand6/ofm_video_venv .venv-video
source .venv-video/bin/activate
export HF_HOME=/storage/scratch1/2/eanand6/hf_cache TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
mkdir -p results/paper logs
SHARD=$((SLURM_ARRAY_TASK_ID - ${SLURM_ARRAY_TASK_MIN:-0}))
NUM_SHARDS=$((${SLURM_ARRAY_TASK_MAX:-0} - ${SLURM_ARRAY_TASK_MIN:-0} + 1))
python -m experiments.paper_video_metrics --device cpu \
  --shard $SHARD --num-shards $NUM_SHARDS
