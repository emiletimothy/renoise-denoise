#!/bin/bash
#SBATCH -J vmetrics2
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100,gpu-h200,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH --constraint="A100-80GB|H200|L40S"
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --exclude=atl1-1-01-004-31-0,atl1-1-01-002-4-0,atl1-1-03-006-1-0
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%A_%a.out

# Usage:
#   sbatch --array=0-7 --export=ALL,MODE=edit,ROWS_GLOB="results/v4_[0-9].jsonl",OUT=results/v4_metrics2.jsonl scripts/metrics2_run.sbatch
set -e
module load python/3.11.9
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
ln -sfn /storage/scratch1/2/eanand6/ofm_video_venv .venv-video
source .venv-video/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1

SHARD=${SLURM_ARRAY_TASK_ID:-0}
NSHARD=${SLURM_ARRAY_TASK_COUNT:-1}
[ -n "$SLURM_ARRAY_TASK_ID" ] || NSHARD=1
NUM_SHARDS=$(( ${SLURM_ARRAY_TASK_MAX:-0} - ${SLURM_ARRAY_TASK_MIN:-0} + 1 ))
OUT="${OUT%.jsonl}_shard${SHARD}.jsonl"
EXTRA=""
[ -n "$REF_GLOB" ] && EXTRA="--ref-glob $REF_GLOB"
[ -n "$SEED" ] && EXTRA="$EXTRA --seed $SEED"
[ -n "$LIMIT" ] && EXTRA="$EXTRA --limit $LIMIT"
python -m experiments.video_metrics2 --mode ${MODE:-edit} \
    --rows-glob "$ROWS_GLOB" --out "$OUT" \
    --shard $SHARD --num-shards $NUM_SHARDS $EXTRA
