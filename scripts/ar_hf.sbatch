#!/bin/bash
#SBATCH -J ar_seq
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100,gpu-rtx6000,gpu-l40s,gpu-h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 8:00:00
#SBATCH --exclude=atl1-1-01-004-31-0,atl1-1-01-002-4-0,atl1-1-03-006-1-0
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1

python -m experiments.ar_baselines --mode seq --hf \
    --model ${MODEL:-Qwen/Qwen2.5-7B-Instruct} \
    --out results/language/streams/ar_rewrite/l3_ar.jsonl
