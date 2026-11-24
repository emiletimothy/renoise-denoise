#!/bin/bash
#SBATCH -J judge
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 8:00:00
#SBATCH -o logs/%x-%j.out

# JOBS: space-separated task::rows::out[:seed_filter] specs, e.g.
#   JOBS="score::results/language/rd_sweep_uniform/l1v_s0.jsonl::results/language/judge_dropped/l1v_judge_s0.jsonl::0"
# BACKEND=hf uses .venv + rdlang.judge_hf (transformers, default 7B);
# BACKEND=vllm uses $RD_SCRATCH/rd_vllm_venv (created on first use) + rdlang.judge (32B default).
set -e
source scripts/env.sh
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

if [ "${BACKEND:-hf}" = "vllm" ]; then
  VENV="$RD_SCRATCH/rd_vllm_venv"
  [ -f "$VENV/bin/activate" ] || "$PY311" -m venv "$VENV"
  source "$VENV/bin/activate"
  python -c "import vllm" 2>/dev/null || {
    pip install -q -U pip
    pip install -q "vllm==0.11.0" "transformers>=4.57"
  }
  MOD=rdlang.judge
  DEFMODEL=Qwen/Qwen2.5-32B-Instruct
else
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
