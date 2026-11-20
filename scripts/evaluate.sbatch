#!/bin/bash
#SBATCH -J rd_eval
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 4:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

# Metrics + judge pass over a results file. Usage:
#   sbatch --export=ALL,ROWS=results/language/l1.jsonl,JUDGE=1 scripts/evaluate.sbatch
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
mkdir -p logs results

python -m experiments.evaluate --rows ${ROWS} --bertscore \
  --ppl-model Qwen/Qwen2.5-0.5B

if [ "${JUDGE:-0}" = "1" ]; then
  python -m rdlang.judge --task score --rows ${ROWS} \
    --out ${ROWS%.jsonl}.judged.jsonl
fi
