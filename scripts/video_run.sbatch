#!/bin/bash
#SBATCH -J rd_video
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 6:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

# Generic video experiment runner. Usage:
#   sbatch --export=ALL,EXP=v0_gen_sources,ARGS="--config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml" scripts/video_run.sbatch
#   sbatch --export=ALL,EXP=v1_rd_curve,ARGS="--config ... --out results/v1.jsonl" scripts/video_run.sbatch
set -e
module load python/3.11.9
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
# login nodes kill heavy procs, so bootstrap the env inside the job.
# (python-venv/1.0 shadows py3.11 with its own 3.8 -- do NOT load it)
if [ ! -f /storage/scratch1/2/eanand6/ofm_video_venv/bin/activate ] \
   || ! /storage/scratch1/2/eanand6/ofm_video_venv/bin/python -c "import sys; assert sys.version_info >= (3,10)" 2>/dev/null; then
  rm -rf /storage/scratch1/2/eanand6/ofm_video_venv
  python3 -m venv /storage/scratch1/2/eanand6/ofm_video_venv
fi
ln -sfn /storage/scratch1/2/eanand6/ofm_video_venv .venv-video
source .venv-video/bin/activate
python -c "import ltx_video" 2>/dev/null || {
  pip install -q -U pip
  pip install -q -r requirements-video.txt
  pip install -q -e external_LTX-Video
}
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
mkdir -p logs results

# array jobs auto-shard the pair list and suffix the --out file per task;
# shard index is relative to SLURM_ARRAY_TASK_MIN (0/1 when not an array)
if [[ -n "$SLURM_ARRAY_TASK_ID" ]]; then
  SHARD=$((SLURM_ARRAY_TASK_ID - ${SLURM_ARRAY_TASK_MIN:-0}))
  NUM_SHARDS=$((${SLURM_ARRAY_TASK_MAX:-0} - ${SLURM_ARRAY_TASK_MIN:-0} + 1))
  # only the value right after --out gets the per-task suffix (a bare
  # .jsonl rewrite would also hit e.g. --pairs ...jsonl)
  ARGS=$(sed -E "s#(--out [^ ]+)\.jsonl#\1_${SLURM_ARRAY_TASK_ID}.jsonl#" \
    <<< "$ARGS")
  case "$EXP" in
    v1_*|v2_*|v3_*|v4_*)
      [[ "$ARGS" == *"--shard"* ]] || \
        ARGS="$ARGS --shard $SHARD --num-shards $NUM_SHARDS";;
  esac
fi

python -m experiments.${EXP} ${ARGS}
