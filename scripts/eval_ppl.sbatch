#!/bin/bash
#SBATCH -J l1v_ppl
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100,gpu-rtx6000,gpu-l40s,gpu-h200
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=48G
#SBATCH -t 4:00:00
#SBATCH --exclude=atl1-1-01-004-31-0,atl1-1-01-002-4-0,atl1-1-03-006-1-0
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1

for f in results/language/rd_sweep_uniform/l1v_s*.jsonl; do
  n=$(basename $f .jsonl | sed 's/l1v_//')
  [ -f results/language/rd_sweep_uniform/perplexity/l1v_ppl_${n}.metrics.jsonl ] && { echo "skip $n"; continue; }
  python -m experiments.evaluate --rows $f \
    --ppl-model Qwen/Qwen2.5-0.5B \
    --out results/language/rd_sweep_uniform/perplexity/l1v_ppl_${n}.metrics.jsonl
done
echo done
