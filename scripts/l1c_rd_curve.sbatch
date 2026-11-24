#!/bin/bash
#SBATCH -J rd_l1c
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --array=0-10
#SBATCH -o logs/%x-%A_%a.out

# L1: shard the s-grid across array tasks — each task runs one s value.
set -e
source scripts/env.sh
source .venv/bin/activate

S=$(python -c "print(${SLURM_ARRAY_TASK_ID}/10)")
python -m experiments.l1_rd_curve \
  --renoise confidence --out results/language/rd_sweep_confidence/l1c_s${SLURM_ARRAY_TASK_ID}.jsonl \
  --s-list ${S} --n-seeds ${N_SEEDS:-1} \
  --sources ${SOURCES:-seed_sources.jsonl}
echo "s=${S} done"
