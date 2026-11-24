#!/bin/bash
#SBATCH -J ar_seq
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out

set -e
source scripts/env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

python -m experiments.ar_baselines --mode seq --hf \
    --model ${MODEL:-Qwen/Qwen2.5-7B-Instruct} \
    --out results/language/streams/ar_rewrite/l3_ar.jsonl
