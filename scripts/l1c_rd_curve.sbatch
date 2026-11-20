#!/bin/bash
#SBATCH -J rd_l1c
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 6:00:00
#SBATCH --array=0-10
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%A_%a.out

# L1: shard the s-grid across array tasks — each task runs one s value.
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
mkdir -p logs results

S=$(python -c "print(${SLURM_ARRAY_TASK_ID}/10)")
python -m experiments.l1_rd_curve \
  --renoise confidence --out results/language/rd_sweep_confidence/l1c_s${SLURM_ARRAY_TASK_ID}.jsonl \
  --s-list ${S} --n-seeds ${N_SEEDS:-1} \
  --sources ${SOURCES:-seed_sources.jsonl}
echo "s=${S} done"
