#!/bin/bash
#SBATCH -J lang_metrics
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x-%j.out

set -e
source scripts/env.sh
source .venv/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python -c "import torch; torch.set_num_threads(8)"

for spec in ${JOBS}; do
  GLOB="${spec%%::*}"; OUT="${spec##*::}"
  python -m experiments.paper_lang_metrics --device cpu \
    --rows-glob "$GLOB" --out "$OUT"
done
