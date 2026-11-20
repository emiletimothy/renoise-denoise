#!/bin/bash
#SBATCH -J lang_metrics
#SBATCH -A gts-gbrand7
#SBATCH -p cpu-small
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
python -c "import torch; torch.set_num_threads(8)"

for spec in ${JOBS}; do
  GLOB="${spec%%::*}"; OUT="${spec##*::}"
  python -m experiments.paper_lang_metrics --device cpu \
    --rows-glob "$GLOB" --out "$OUT"
done
