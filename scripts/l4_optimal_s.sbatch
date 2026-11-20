#!/bin/bash
#SBATCH -J rd_l4
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%A_%a.out

# L4: finer s grid + more seeds; --likelihood adds the MC oracle proxy.
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
mkdir -p logs results

python -m experiments.l4_optimal_s \
  --out results/language/l4_optimal_s/l4_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --sources ${SOURCES:-seed_sources.jsonl} \
  --n-seeds ${N_SEEDS:-5} ${LL_FLAG:-}
