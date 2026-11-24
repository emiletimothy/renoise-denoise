#!/bin/bash
#SBATCH -J rd_l3b
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out

set -e
source scripts/env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python -m experiments.l3_sequential \
  --out results/language/streams/rd_s0.3_0.5_0.7/${OUT_PREFIX:-l3b}_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --rd-s-list ${RD_S_LIST:-0.7,0.5,0.3} --arms ${ARMS:-rd,regen} \
  --n-seeds ${N_SEEDS:-2}
