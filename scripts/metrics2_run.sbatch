#!/bin/bash
#SBATCH -J vmetrics2
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH -o logs/%x-%A_%a.out

# Usage:
#   sbatch --array=0-7 --export=ALL,MODE=edit,ROWS_GLOB="results/v4_[0-9].jsonl",OUT=results/v4_metrics2.jsonl scripts/metrics2_run.sbatch
set -e
source scripts/env.sh
ln -sfn "$RD_SCRATCH/rd_video_venv" .venv-video
source .venv-video/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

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
