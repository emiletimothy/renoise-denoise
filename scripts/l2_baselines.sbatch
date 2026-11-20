#!/bin/bash
#SBATCH -J rd_l2
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%A_%a.out

# L2: shard source/pair jobs across array tasks.
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
mkdir -p logs results

python -m experiments.l2_baselines \
  --out results/language/l2_baselines/l2_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --sources ${SOURCES:-seed_sources.jsonl} \
  --n-seeds ${N_SEEDS:-3} --s-list 0.3,0.5,0.8
