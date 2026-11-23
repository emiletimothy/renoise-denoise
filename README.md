# OnlineFlowMatching

Experiments for *"Partial Renoising for Conditional Multi-Modal Generation"* —
a modality-agnostic renoise–denoise (RD) framework for interactive conditional
generation.

When the condition updates (`c_i -> c_{i+1}`), we don't regenerate from
scratch: we renoise the existing sample `x` through the modality's forward
channel `K_s` (`x_s = s·x + (1-s)·ε` for Gaussian channels), then denoise the
remainder under `c_{i+1}`. The preservation knob `s` sweeps a
faithfulness–continuity tradeoff:

- `s=1` — keep the source (no update)
- `s=0` — full renoise = regeneration under the new condition
- interior `s` — graded edits that inherit structure from the source

Three instantiations, one mechanism:

| modality | channel `K_s` | backbone | repo |
|---|---|---|---|
| language | **erasure** — Bernoulli remask w.p. `1−s` | LLaDA-8B masked diffusion | `rdlang/` |
| video | **Gaussian** on VAE latents — schedule truncation | LTX-Video 2B distilled | `rdvideo/` |
| robot policy | **Gaussian** on the action-chunk tail | Diffusion Policy (PushT) | `experiments/r1_*` |
| image | **Gaussian** on VAE latents, mixed at exactly `s` | FLUX.1-dev | `rdimage/` |

## Layout

```
rdlang/                 # LLaDA erasure-channel RD
  renoise.py            #   uniform | confidence-targeted remasking
  rd_generate.py        #   rd_update(): [prompt | renoised src] -> denoise
  llada_generate.py     #   vendored sampler helpers (ML-GSAI/LLaDA)
  models.py, io.py, metrics.py, judge.py
rdimage/
  flux_rd.py            # FLUX wrapper: generate / rd_edit / swap_edit, Euler
                        # loop identical to FluxPipeline's
  metrics.py            # CLIP-T, LPIPS, DINOv2 distance to the source
rdvideo/
  ltx_rd.py             # LTX wrapper: rd_edit / swap_edit / field_edit /
                        # generate — renoise at exact sigma via a
                        # prepare_latents patch (distilled = 8-step grid)
experiments/
  l1_rd_curve.py        # language: s-sweep -> tradeoff curve
  l2_baselines.py       # regen / rd / mid-trajectory swap / keepall
  l3_sequential.py      # condition streams c0->cT
  l4_optimal_s.py       # empirical s* vs update magnitude
  v0_gen_sources.py     # video: source-clip generation
  v1_rd_curve.py        # video: s-sweep + naive-swap arm
  v2_sequential.py      # video: sequential prompt updates
  v3_field.py           # video: per-segment conditioning "noise field"
  r1_pusht_demo.py      # robot: disturbance -> replan vs RD s-sweep
  i1_edit.py            # image: one edit at chosen s
  i1_rd_curve.py        # image: s-sweep + regen + naive-swap arm
  i1_analyze.py         # image: curve over s, edit onset, Algorithm 2 s*
  evaluate.py           # post-hoc metrics + judge
  report.py             # self-contained HTML report (tabs: video/lang/robot)
data/                   # sources, condition pairs, update streams
external_LTX-Video/     # vendored Lightricks/LTX-Video + our ms-pipeline fix
scripts/                # sbatch runners (lang / video / robot) + env setup
```

## The mapping

| paper object | this code |
|---|---|
| state `x_tau` | token seq / video latents / normalized action chunk |
| renoise `K_s` | `rdlang/renoise.py` (Bernoulli remask) · LTX `prepare_latents` mix `x_σ=σε+(1−σ)x` · `scheduler.add_noise` on action tail |
| conditional denoise | LLaDA mask predictor · LTX DiT under `c_new` · policy model |
| naive swap baseline | `rd_update(cond_swap_at=k)` · `swap_edit` (two-stage prompt transplant) |
| regen baseline | `s=0` routes to fresh generation |
| per-segment noise field | V3 `ConditioningItem` strengths (prefix≈1, suffix=s) |
| bounded update cost | NFE/step counts + wall-clock logged per row |

## Images

FLUX.1-dev, 512 px, 28-step schedule, guidance 3.5. Here `s` is the noise level of
Algorithm 1: `y = (1-s)·x + s·ε`, `s=0` keeps the source and `s=1` regenerates.
Sources are generated under `c` (seed 8), so `x ~ p_c` with no VAE round trip.
Needs access to the gated FLUX.1-dev weights and a 40 GB GPU.

```bash
pip install -r requirements-image.txt
python -m experiments.i1_edit --s 0.8 0.85 0.94     # house cat -> tiger
python -m experiments.i1_rd_curve --out results/i1.jsonl --image-dir results/i1_images
python -m experiments.i1_analyze --in 'results/i1*.jsonl'
```

`i1_rd_curve` covers the 39 pairs in `data/image_pairs.jsonl` (4 tiers, 21 sources) at 14
noise levels and three renoising seeds; shard it with `--shard/--num-shards`.

## Running on Phoenix (PACE)

Heavy deps bootstrap inside the job (login nodes kill heavy procs). Models
pull from HF into scratch cache — nothing lands on the laptop.

```bash
# language (py3.8 venv, transformers<4.40)
sbatch scripts/l1_rd_curve.sbatch      # 11-way s grid, array per s
sbatch scripts/l2_baselines.sbatch     # 4-way source shard
sbatch scripts/l3_sequential.sbatch
sbatch scripts/l4_optimal_s.sbatch

# video (py3.11 venv, ltx_video editable install)
sbatch --export=ALL,EXP=v0_gen_sources,ARGS="--config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml" scripts/video_run.sbatch
sbatch --export=ALL,EXP=v1_rd_curve,ARGS="--config ... --shard 0 --num-shards 5 --s-list 0;0.2;0.4;0.6;0.8;1.0 --out results/v1_s0.jsonl --video-dir results/v1_clips" scripts/video_run.sbatch
# NB: use ';' not ',' in --export list args (slurm eats commas)

# robot (py3.8 venv; gym==0.21 needs pip<24.1+wheel<0.40 toolchain)
git clone https://github.com/real-stanford/diffusion_policy external_diffusion_policy
curl -L -o ckpt/pusht.ckpt "https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim/pusht/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt"
sbatch --export=ALL,EXP=r1_pusht_demo,ARGS="--ckpt ckpt/pusht.ckpt --out results/r1_sweep --update-step 60 --s-list 0.2;0.4;0.6;0.8" scripts/robot_run.sbatch
```

## Report

```bash
rsync -av --include='*/' --include='*.jsonl' --include='*.json' \
  --include='*.mp4' --exclude='*' HOST:path/to/results/ results/
python -m experiments.report --results results --out results/report.html
python -m http.server -d . 8471   # -> localhost:8471/results/report.html
```

Language cards show source-vs-output with word-level diffs; video cards show
source clip + edit grid with arm/s badges; the robotics tab embeds
replan-vs-RD players with jerk stats (`||Δa||`, max near update boundary).
Tabs deep-link via `#video` / `#lang` / `#robot`.

## Row schemas

Language: `{"experiment","arm","source_id","pair_id","tier","s","seed",
"instruction","source_text","output_text","n_masked","nfe","wall_s",...}`

Video: `{"experiment","arm","source_id","pair_id"|"stream_id","s"|"tau",
"seed","instruction","c0","video_path",...}`

Robot: `{arm, s, update_step, actions[300x2], updates[{t,n_steps,s}]}`

## Implementation notes / honest caveats

- **LTX-distilled σ-grid**: the 8-step distilled model rejects arbitrary
  denoise timesteps. `ltx_rd._renoise_sigma` patches `prepare_latents` to mix
  at the *exact* requested σ while the loop sees only allowed steps ≤ σ.
- **`s=0` == regeneration**: `rd_edit` routes `σ≥1` to `generate()` — LTX
  refuses `media_items` at `timestep=1.0`.
- **Multiscale pass-2**: `media_items` must be dropped before the refine pass
  (patched in our vendored `pipeline_ltx_video.py`) — it would otherwise hit
  the "latents and media_items both provided" assert.
- **V3 field**: per-segment `ConditioningItem` strengths are *soft*
  conditioning, not exact per-latent σs — a per-frame sigma map would need a
  Diffusion-Forcing-style model.
- **PushT obs**: the released lowdim ckpt consumes the first 20 dims of the
  keypoints env's 40-dim `obs∥mask` output.

## Reproducing figures

- L1: plot metric-vs-`s` per tier from `results/l1v_s*.jsonl` (V100 fp16 ==
  A100 bf16 verified deterministic)
- V1: `results/v1_clips/{src}__{pair}__s{S}__{seed}.mp4` + `swap*`
- R1: `results/r1_sweep_*/rd_s{20..80}.mp4` + jerk traces from `*.json`
