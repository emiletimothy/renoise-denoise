#!/bin/bash
#SBATCH -J judge
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint=A100-80GB
#SBATCH -t 8:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

# JOBS: space-separated task::rows::out[:seed_filter] specs, e.g.
#   JOBS="score::results/language/rd_sweep_uniform/l1v_s0.jsonl::results/language/judge_dropped/l1v_judge_s0.jsonl::0"
# BACKEND=hf uses .venv + rdlang.judge_hf (transformers, default 7B);
# BACKEND=vllm uses ofm_vllm_venv + rdlang.judge (32B default).
set -e
module load python/3.11.9
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1

if [ "${BACKEND:-hf}" = "vllm" ]; then
  source /storage/scratch1/2/eanand6/ofm_vllm_venv/bin/activate
  MOD=rdlang.judge
  DEFMODEL=Qwen/Qwen2.5-32B-Instruct
else
  module load python-venv/1.0 2>/dev/null || true
  source .venv/bin/activate
  MOD=rdlang.judge_hf
  DEFMODEL=Qwen/Qwen2.5-7B-Instruct
fi

for spec in ${JOBS}; do
  IFS='::' read -ra F <<< "$spec"
  TASK="${F[0]}"; ROWS="${F[1]:-}"; OUT="${F[2]:-}"
  # fields are colon-separated without empty middle fields
  IFS=':' read -ra G <<< "$spec"
  TASK="${G[0]}"; ROWS="${G[1]}"; OUT="${G[2]}"; SF="${G[3]:-}"
  EXTRA=""
  [ -n "$SF" ] && EXTRA="--seed-filter $SF"
  echo "=== $TASK $ROWS -> $OUT"
  python -m $MOD --task $TASK --rows "$ROWS" --out "$OUT" \
      --model ${MODEL:-$DEFMODEL} $EXTRA
done
echo ALLDONE
