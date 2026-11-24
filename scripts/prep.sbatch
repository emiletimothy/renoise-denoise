#!/bin/bash
#SBATCH -J rd_prep
#SBATCH --gres=gpu:1
#SBATCH -c 2
#SBATCH --mem=16G
#SBATCH -t 0:30:00
#SBATCH -o logs/%x-%j.out

# Prep: pull ~300 yelp sources, merge with bundled seeds -> sources_all.jsonl
set -e
source scripts/env.sh
source .venv/bin/activate

python data/build_sources.py --out data/sources_hf.jsonl --n-per-task 150
cat data/seed_sources.jsonl data/sources_hf.jsonl > data/sources_all.jsonl
wc -l data/sources_all.jsonl
