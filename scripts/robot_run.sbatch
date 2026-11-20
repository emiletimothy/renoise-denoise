#!/bin/bash
#SBATCH -J rd_robot
#SBATCH -A gts-gbrand7
#SBATCH -p gpu-a100
#SBATCH --gres=gpu:a100:1
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -t 1:00:00
#SBATCH -o /storage/home/hcoda1/2/eanand6/OnlineFlowMatching/logs/%x-%j.out

# PushT robot demos. Usage:
#   sbatch --export=ALL,ARGS="--ckpt ckpt/pusht.ckpt --out results/robotics/r1/r1_demo" scripts/robot_run.sbatch
set -e
module load python/3.11.9 python-venv/1.0
cd /storage/home/hcoda1/2/eanand6/OnlineFlowMatching

# bootstrap robot env inside the job (login nodes kill heavy procs).
# python-venv/1.0 gives py3.8 -- needed for gym==0.21.
if [ ! -f /storage/scratch1/2/eanand6/ofm_robot_venv/bin/activate ]; then
  python3 -m venv /storage/scratch1/2/eanand6/ofm_robot_venv
fi
ln -sfn /storage/scratch1/2/eanand6/ofm_robot_venv .venv-robot
source .venv-robot/bin/activate
python -c "import diffusion_policy, pandas, matplotlib" 2>/dev/null || {
  pip install -q "pip<24.1" "setuptools<66" "wheel<0.40"  # gym==0.21 needs old toolchain
  pip install -q -r requirements-robot.txt
  pip install -q -e external_diffusion_policy
}

# checkpoints live on their data server
mkdir -p ckpt
if [ ! -f ckpt/pusht.ckpt ]; then
  curl -sL -o ckpt/pusht.ckpt \
    "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt"
fi
if [[ "$ARGS" == *"--env lift"* ]] && [ ! -f ckpt/lift.ckpt ]; then
  curl -sL -o ckpt/lift.ckpt \
    "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/lift_ph/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt"
fi
if [[ "$ARGS" == *"--env blockpush"* ]] && [ ! -f ckpt/blockpush.ckpt ]; then
  curl -sL -o ckpt/blockpush.ckpt \
    "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/block_pushing/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt"
fi

# per-env heavier deps (kept out of the base venv)
if [[ "$ARGS" == *"--env blockpush"* ]]; then
  python -c "import pybullet, absl" 2>/dev/null || \
    pip install -q pybullet absl-py
  if [ ! -f third_party/py/envs/assets/block2.urdf ]; then
    # URDF assets are vendored in BET's envs/assets (upstream third_party)
    mkdir -p third_party/py/envs/assets \
      third_party/bullet/examples/pybullet/gym/pybullet_data
    for f in block.urdf block2.urdf zone.urdf zone2.urdf insert.urdf \
             workspace.urdf; do
      curl -sL -o "third_party/py/envs/assets/$f" \
        "https://raw.githubusercontent.com/notmahi/bet/main/envs/assets/$f"
    done
    cp "$(python -c 'import pybullet_data,os;print(os.path.dirname(pybullet_data.__file__))')/plane.urdf" \
      third_party/bullet/examples/pybullet/gym/pybullet_data/plane.urdf
  fi
fi
if [[ "$ARGS" == *"--env lift"* ]]; then
  export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
  python -c "import robomimic, robosuite" 2>/dev/null || {
    pip install -q free-mujoco-py==2.1.6
    pip install -q "robosuite @ https://github.com/cheng-chi/robosuite/archive/277ab9588ad7a4f4b55cf75508b44aa67ec171f0.tar.gz"
    pip install -q robomimic==0.2.0
  }
  # this mujoco-py picks its GL shim via nvidia-smi/Ubuntu-dir detection,
  # which cannot succeed on these RHEL nodes -> force the EGL GPU builder
  # before the first import (osmesa headers don't exist here)
  BP=$(find "$VIRTUAL_ENV" -name builder.py -path "*mujoco_py*" | head -1)
  if [ -n "$BP" ]; then
    sed -i 's/Builder = LinuxCPUExtensionBuilder/Builder = LinuxGPUExtensionBuilder/' "$BP"
  fi
  # the EGL builder's fix_shared_library calls the patchelf binary, which is
  # not a module here — the PyPI wheel bundles it into venv/bin
  command -v patchelf >/dev/null 2>&1 || pip install -q patchelf
  # the builder rewrites the GL deps to $LD_LIBRARY_PATH/lib{EGL,OpenGL};
  # point those at the system libs (RHEL keeps them in /usr/lib64)
  MJBIN="$VIRTUAL_ENV/lib/python3.8/site-packages/mujoco_py/binaries/linux/mujoco210/bin"
  if [ -d "$MJBIN" ]; then
    ln -sf /usr/lib64/libEGL.so.1 "$MJBIN/libEGL.so.1"
    ln -sf /usr/lib64/libOpenGL.so.0 "$MJBIN/libOpenGL.so.0"
  fi
fi

export HF_HOME=${HF_HOME:-/storage/scratch1/2/eanand6/hf_cache}
export TOKENIZERS_PARALLELISM=false SDL_VIDEODRIVER=dummy MPLBACKEND=Agg

# array jobs auto-shard the (seed, impulse) product; the shard index is
# relative to SLURM_ARRAY_TASK_MIN (0/1 when not an array job)
SHARD=0; NUM_SHARDS=1
if [[ -n "$SLURM_ARRAY_TASK_ID" ]]; then
  SHARD=$((SLURM_ARRAY_TASK_ID - ${SLURM_ARRAY_TASK_MIN:-0}))
  NUM_SHARDS=$((${SLURM_ARRAY_TASK_MAX:-0} - ${SLURM_ARRAY_TASK_MIN:-0} + 1))
  # re-running a sparse subset of a grid (e.g. --array=2,4,7): pass the
  # original shard count so task IDs map to the same cells
  if [[ -n "$TOTAL_SHARDS" ]]; then
    SHARD=$SLURM_ARRAY_TASK_ID; NUM_SHARDS=$TOTAL_SHARDS
  fi
fi
python -m experiments.${EXP:-r1_pusht_demo} ${ARGS} \
  --shard $SHARD --num-shards $NUM_SHARDS
