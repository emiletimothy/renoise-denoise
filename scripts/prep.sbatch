#!/bin/bash
#SBATCH -J rd_prep
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

# Prep: pull ~300 yelp sources, merge with bundled seeds -> sources_all.jsonl
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
source .venv/bin/activate
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1

python data/build_sources.py --out data/sources_hf.jsonl --n-per-task 150
cat data/seed_sources.jsonl data/sources_hf.jsonl > data/sources_all.jsonl
wc -l data/sources_all.jsonl
