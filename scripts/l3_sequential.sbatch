#!/bin/bash
#SBATCH -J rd_l3
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 6:00:00
#SBATCH --array=0-3
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%A_%a.out

# L3: shard streams across array tasks.
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
mkdir -p logs results

python -m experiments.l3_sequential \
  --out results/language/streams/v1_rd_s0.5_old_regen/l3_shard${SLURM_ARRAY_TASK_ID}.jsonl \
  --shard ${SLURM_ARRAY_TASK_ID} --num-shards 4 \
  --rd-s ${RD_S:-0.5} --arms ${ARMS:-rd,regen} --n-seeds ${N_SEEDS:-2}

# AR baseline (sequential) — separate job or same node if time permits:
# python -m experiments.ar_baselines --mode seq --out results/language/streams/ar_rewrite/l3_ar.jsonl
