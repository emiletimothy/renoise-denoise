#!/bin/bash
#SBATCH -J rd_eval
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x-%j.out

# Metrics + judge pass over a results file. Usage:
#   sbatch --export=ALL,ROWS=results/language/l1.jsonl,JUDGE=1 scripts/evaluate.sbatch
set -e
source scripts/env.sh
source .venv/bin/activate

python -m experiments.evaluate --rows ${ROWS} --bertscore \
  --ppl-model Qwen/Qwen2.5-0.5B

if [ "${JUDGE:-0}" = "1" ]; then
  python -m rdlang.judge --task score --rows ${ROWS} \
    --out ${ROWS%.jsonl}.judged.jsonl
fi
