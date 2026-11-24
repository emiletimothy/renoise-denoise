#!/bin/bash
#SBATCH -J rd_l4
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o logs/%x-%A_%a.out

# L4: finer s grid + more seeds; --likelihood adds the MC oracle proxy.
set -e
source scripts/env.sh
source .venv/bin/activate

python -m experiments.l4_optimal_s \
  --out results/language/l4_optimal_s/l4_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --sources ${SOURCES:-seed_sources.jsonl} \
  --n-seeds ${N_SEEDS:-5} ${LL_FLAG:-}
