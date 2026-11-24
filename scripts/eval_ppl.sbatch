#!/bin/bash
#SBATCH -J l1v_ppl
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x-%j.out

set -e
source scripts/env.sh
source .venv/bin/activate

for f in results/language/rd_sweep_uniform/l1v_s*.jsonl; do
  n=$(basename $f .jsonl | sed 's/l1v_//')
  [ -f results/language/rd_sweep_uniform/perplexity/l1v_ppl_${n}.metrics.jsonl ] && { echo "skip $n"; continue; }
  python -m experiments.evaluate --rows $f \
    --ppl-model Qwen/Qwen2.5-0.5B \
    --out results/language/rd_sweep_uniform/perplexity/l1v_ppl_${n}.metrics.jsonl
done
echo done
