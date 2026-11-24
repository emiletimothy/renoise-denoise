#!/bin/bash
#SBATCH -J rd_l3
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out

# L3: shard streams across array tasks.
set -e
source scripts/env.sh
source .venv/bin/activate

python -m experiments.l3_sequential \
  --out results/language/streams/v1_rd_s0.5_old_regen/l3_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --rd-s ${RD_S:-0.5} --arms ${ARMS:-rd,regen} --n-seeds ${N_SEEDS:-2}

# AR baseline (sequential) — separate job or same node if time permits:
# python -m experiments.ar_baselines --mode seq --out results/language/streams/ar_rewrite/l3_ar.jsonl
