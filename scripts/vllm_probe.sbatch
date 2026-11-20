#!/bin/bash
#SBATCH -J vllm_probe
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100,gpu-h200,gpu-l40s,gpu-rtx6000
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH --constraint="A100-80GB|H200|L40S"
#SBATCH -t 2:00:00
#SBATCH --exclude=atl1-1-01-004-31-0,atl1-1-01-002-4-0,atl1-1-03-006-1-0
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

set -e
module load python/3.11.9
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching
VENV=/storage/scratch1/2/eanand6/ofm_vllm_venv
if [ ! -f $VENV/bin/activate ]; then
  python3 -m venv $VENV
fi
source $VENV/bin/activate
python -c "import vllm" 2>/dev/null || {
  pip install -q -U pip
  pip install -q "vllm==0.11.0" "transformers>=4.57"
}
export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python - <<'PY'
import vllm, torch
print("vllm", vllm.__version__, "cuda", torch.version.cuda)
from vllm import LLM, SamplingParams
llm = LLM("Qwen/Qwen2.5-7B-Instruct", max_model_len=1024,
          gpu_memory_utilization=0.8)
out = llm.generate(["Say OK."], SamplingParams(temperature=0, max_tokens=4))
print("PROBE_OK", out[0].outputs[0].text)
PY
