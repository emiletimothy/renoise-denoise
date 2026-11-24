# Shared setup for the job scripts in scripts/. Submit jobs from the repository root:
#   mkdir -p logs && sbatch [-A <account> -p <partition>] scripts/<job>.sbatch
# Venvs and the Hugging Face cache live under $RD_SCRATCH (default: $SCRATCH, else ./.cache).
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export RD_SCRATCH=${RD_SCRATCH:-${SCRATCH:-$PWD/.cache}}
export HF_HOME=${HF_HOME:-$RD_SCRATCH/hf_cache}
export TOKENIZERS_PARALLELISM=false HF_HUB_DISABLE_XET=1
PY38=${PY38:-python3.8}     # language and robot venvs (transformers 4.38, gym 0.21)
PY311=${PY311:-python3.11}  # video and vLLM venvs (LTX-Video needs Python >= 3.10)
mkdir -p logs results "$HF_HOME"
