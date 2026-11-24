#!/bin/bash
#SBATCH -J rd_l2
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out

# L2: shard source/pair jobs across array tasks.
set -e
source scripts/env.sh
source .venv/bin/activate

python -m experiments.l2_baselines \
  --out results/language/l2_baselines/l2_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --sources ${SOURCES:-seed_sources.jsonl} \
  --n-seeds ${N_SEEDS:-3} --s-list 0.3,0.5,0.8
