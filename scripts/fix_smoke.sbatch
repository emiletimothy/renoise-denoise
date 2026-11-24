#!/bin/bash
#SBATCH -J fix_smoke
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 4:00:00
#SBATCH -o logs/%x-%j.out

set -e
source scripts/env.sh
ln -sfn "$RD_SCRATCH/rd_video_venv" .venv-video
source .venv-video/bin/activate
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p results/video/fix_smoke

CFG=external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml

python -m experiments.fix_smoke --config $CFG --outdir results/video/fix_smoke

# (e) V2 smoke: 1 stream, cumulative prompt mode, then rerun -> 0 new rows
wc -l results/video/fix_smoke/v2.jsonl 2>/dev/null || echo "v2.jsonl: 0 rows (pre-run)"
python -m experiments.v2_sequential --config $CFG \
    --out results/video/fix_smoke/v2.jsonl --video-dir results/video/fix_smoke/v2_clips \
    --limit 1
echo "after run 1: $(wc -l < results/video/fix_smoke/v2.jsonl) rows"
python -m experiments.v2_sequential --config $CFG \
    --out results/video/fix_smoke/v2.jsonl --video-dir results/video/fix_smoke/v2_clips \
    --limit 1
echo "after run 2: $(wc -l < results/video/fix_smoke/v2.jsonl) rows"
python - <<'EOF'
import json
rows = [json.loads(l) for l in open('results/video/fix_smoke/v2.jsonl')]
print("v2 rows:", len(rows))
for r in rows:
    print(r["arm"], r["tau"], "sigma", r.get("sigma"),
          "| instr:", r["instruction"][:40],
          "| used:", (r.get("prompt_used") or "")[:70])
EOF
