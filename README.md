# Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control

When the condition of a generated sample changes from `c` to `c′`, **renoise–denoise (RD)** pushes the
current sample `x` back to noise level `s` with the model's own forward process and denoises it again
under `c′`. `s = 0` keeps `x` and `s = 1` regenerates from scratch. The levels in between trade
faithfulness to `c′` against preservation of `x`, and they cost only the denoising steps below `s`.
Algorithm 2 selects `s` per instance from one-step probes of the denoiser. RD needs no training; this
repository applies the same primitive to four pretrained models:

| Modality | Renoising to level `s` | Model | Code |
|---|---|---|---|
| Language | mask each token with probability `s` | LLaDA-8B-Instruct | `rdlang/` |
| Image | `y = (1−s)·x + s·ε` on VAE latents | FLUX.1-dev | `rdimage/` |
| Video | `y = (1−s)·x + s·ε` on VAE latents | LTX-Video 2B v0.9.8 (distilled) | `rdvideo/` |
| Robot policy | DDPM forward process on the action chunk | Diffusion Policy (PushT, BlockPush, Lift) | `experiments/r1_pusht_demo.py`, `experiments/r3_robot.py` |

## Layout

```
rdlang/              language RD on LLaDA: erasure channels, rd_update, metrics, LLM judge
rdimage/             image RD on FLUX.1-dev (FluxRD) and image metrics
rdvideo/             video RD on LTX-Video: rd_edit, swap_edit, field_edit, probe_x1
experiments/         experiment entry points, analysis, and the paper's table/figure scripts
data/                sources, edit pairs and update streams for every modality
scripts/             Slurm job scripts and environment setup
results/             logged runs, media, and the paper's tables and figures (see results/README.md)
external_LTX-Video/  vendored LTX-Video with a fix to the multi-scale pipeline
```

## Convention for `s`

In the paper, `s` is the renoising strength: the noise level the sample is pushed back to, with `s = 0`
keeping the source and `s = 1` regenerating. Some experiment scripts predate this convention and take
the preservation level `p = 1 − s` instead:

| Scripts | `--s-list` / logged `s` |
|---|---|
| image (`i1_*`), video `v4_*`, video and image swap arms (`sigma_swap`) | noise level `s` |
| language (`l1`–`l4`), video `v1`–`v3`, robot (`r1_pusht_demo`, `r3_robot`) | preservation `p = 1 − s` |

For `v3` the value is the conditioning strength of the edited segment (higher means more preserved).
`make_lang_ablation`, `make_lang_examples`, `make_v4_r3_tables`, `make_video_extra` and
`make_robot_frames` convert to the paper's convention. The earlier `make_paper_figures` labels the
logged preservation values directly.

## Setup

The modalities pin conflicting dependencies, so each one gets its own environment:

| Environment | Python | Install |
|---|---|---|
| language | 3.8 | `pip install -r requirements.txt` |
| image | 3.12 | `pip install -r requirements-image.txt` |
| video | 3.11 | `pip install -r requirements-video.txt && pip install -e external_LTX-Video` |
| robot | 3.8 | see [Robot policy](#robot-policy) |
| tables and figures (CPU only) | 3.10+ | see [Paper tables and figures](#paper-tables-and-figures) |

Models download from the Hugging Face Hub on first use. FLUX.1-dev is gated: accept its license and run
`huggingface-cli login` before the image experiments. Each GPU job uses a single GPU. The paper's runs
used A100 (80 GB) and H200 GPUs, and the image experiments fit on a 40 GB A100.

## Experiments

Each experiment is a module run from the repository root as `python -m experiments.<name>`. Rows are
appended to the `--out` JSONL file. Most scripts split their work with `--shard/--num-shards` and take
`--limit` for smoke runs, and each script's docstring documents its arguments and outputs. Result paths
below are relative to `results/`.

### Language

LLaDA-8B-Instruct with 20 edit pairs (`data/condition_pairs.jsonl`) in four tiers, from light rewrites
to genre changes, and 16 multi-step update streams (`data/streams.jsonl`). The sweeps use the bundled
sources plus Yelp reviews:

```bash
python data/build_sources.py --out data/sources_hf.jsonl --n-per-task 150
cat data/seed_sources.jsonl data/sources_hf.jsonl > data/sources_all.jsonl
```

| Experiment | Command | Results |
|---|---|---|
| RD curve over `s` | `l1_rd_curve --sources sources_all.jsonl --s-list 0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1 --n-seeds 3 --out <file>` | `language/rd_sweep_uniform/` |
| Confidence-ranked erasure | the same with `--renoise confidence --n-seeds 1` | `language/rd_sweep_confidence/` |
| Sequential updates | `l3_sequential --rd-s-list 0.7,0.5,0.3 --arms rd,regen --n-seeds 2 --out <file>` | `language/streams/` |
| Autoregressive rewrite baselines | `ar_baselines --mode single` / `--mode seq` | `language/ar_rewrite_single_edit/`, `language/streams/ar_rewrite/` |
| Matched-compute baselines; `s*` vs. edit size | `l2_baselines`, `l4_optimal_s` | — |
| Metrics | `paper_lang_metrics` (token F1, edit similarity, SST-2 target probability); `evaluate --ppl-model Qwen/Qwen2.5-0.5B` (perplexity) | `paper/lang_metrics.jsonl`, `language/rd_sweep_uniform/perplexity/` |

### Image

FLUX.1-dev at 512 px with its 28-step schedule and guidance 3.5. There are 21 source prompts
(`data/image_sources.jsonl`) and 39 edit pairs in four tiers: attribute, style, subject and scene
(`data/image_pairs.jsonl`). Sources are generated under `c` (seed 8), so `x ~ p_c` with no VAE round trip.

```bash
python -m experiments.i1_edit --s 0.8 0.85 0.94           # one edit (house cat -> tiger), results/image/i1_edit/
python -m experiments.i1_rd_curve --out results/i1.jsonl   # 14 noise levels x 3 renoising seeds, plus regen and swap arms
python -m experiments.i1_analyze --in 'results/i1*.jsonl'  # curve over s, edit onset per tier, Algorithm 2's s*, swap vs. RD
```

`i1_rd_curve` first checks that `FluxRD`'s sampler reproduces `FluxPipeline`. It then writes images to
`results/image/i1/` and logs Algorithm 2's probes `g` and `F̂` on every RD row.

### Video

LTX-Video 2B v0.9.8 distilled with its multi-scale pipeline: 97 frames at 512×768, 24 fps. Every script
takes `--config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml`. Sources are 7 clips generated
by the model itself, with 15 edit pairs (`data/video_pairs.jsonl`), 9 near-field pairs
(`--pairs video_pairs_near.jsonl`) and 6 prompt streams (`data/video_streams.jsonl`).

| Experiment | Script | Results |
|---|---|---|
| Source clips | `v0_gen_sources` | `video/sources/` |
| V1: RD over `s` and naive swap | `v1_rd_curve` | `v1_s*.jsonl`, `v1n_*.jsonl`, `video/v1/` |
| V2: sequential prompt updates | `v2_sequential` | `v2b_*.jsonl` (RD at `s = 0.975` and regeneration), `v2c_*.jsonl` (RD at `s = 0.9094`), `video/v2b/`, `video/v2c/` |
| V3: segment-localized noise field | `v3_field` | `v3_s*.jsonl`, `video/v3/` |
| V4: RD at every schedule level, with Algorithm 2's probes | `v4_optimal_s`, then `v4_analyze` | `v4_[0-4].jsonl`, `v4n_*.jsonl`, `video/v4/`, `video/v4n/`, `v4_report.md` |
| V5: conditioning swap at matched noise level | `v1_rd_curve --s-list "" --n-seeds 3` | `v5swap_*.jsonl`, `v5swapn_*.jsonl`, `video/v5swap/`, `video/v5swapn/` |
| Cost of Algorithm 2 | `v4_cost` (exact NFE replay), `v4_timing` (wall clock) | `v4_cost_*.jsonl`, `v4_timing_{a100,h200}.jsonl` |
| Metrics | `paper_video_metrics` (CLIP-T, LPIPS); `video_metrics2` (adds worst-frame CLIP-T, DINOv2, temporal consistency) | `paper/video_metrics*.jsonl`, `*_metrics2_shard*.jsonl` |

The main V4 run (15 pairs × 3 seeds) and its offline λ sweep:

```bash
python -m experiments.v4_optimal_s --config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml \
    --out results/v4.jsonl --video-dir results/video/v4 --n-seeds 3
python -m experiments.v4_analyze --in 'results/v4_[0-9].jsonl' --out results/v4_summary --fig results/figures/v4_lambda.png
```

### Robot policy

These experiments use pretrained Diffusion Policy checkpoints for PushT, BlockPush and robomimic Lift.
An object is disturbed mid-episode, and the policy reacts either by replanning from noise or by applying
RD to its in-flight action chunk. Setup (Python 3.8):

```bash
git clone https://github.com/real-stanford/diffusion_policy external_diffusion_policy
pip install "pip<24.1" "setuptools<66" "wheel<0.40"   # gym==0.21 needs the old toolchain
pip install -r requirements-robot.txt && pip install -e external_diffusion_policy

mkdir -p ckpt
DP=https://diffusion-policy.cs.columbia.edu/data/experiments/low_dim
curl -L -o ckpt/pusht_cnn.ckpt $DP/pusht/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt
curl -L -o ckpt/lift_cnn.ckpt  $DP/lift_ph/diffusion_policy_cnn/train_0/checkpoints/latest.ckpt
curl -L -o ckpt/pusht.ckpt     $DP/pusht/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt
curl -L -o ckpt/lift.ckpt      $DP/lift_ph/diffusion_policy_transformer/train_0/checkpoints/latest.ckpt
```

Lift also needs robosuite, robomimic and MuJoCo, and BlockPush needs pybullet. `scripts/robot_run.sbatch`
installs both on first use.

| Experiment | Command | Results |
|---|---|---|
| Long open-loop chunks | `r3_robot --exp longchunk --env lift --ckpt ckpt/lift_cnn.ckpt --update-step 16 --impulse 0.04 --react-delay 2 --out results/robotics/r3b` | `robotics/r3b/longchunk_*` |
| Fixed compute budget | `r3_robot --exp budget --env lift --ckpt ckpt/lift_cnn.ckpt --update-step 16 --impulse 0.04 --budgets 20,10,7 --out results/robotics/r3b` | `robotics/r3b/budget_*` |
| Disturbance grids (replan vs. RD over `s`) | `r1_pusht_demo` | `robotics/r2/` |

For PushT, use `--env pusht --ckpt ckpt/pusht_cnn.ckpt --update-step 60 --impulse 100`. Both `r3_robot`
grids run 50 seeds by default, and `python experiments/r3_summarize.py results/robotics/r3b` prints
per-arm tables.

## Paper tables and figures

The scripts below rebuild the paper's tables and figures from the shipped results on a CPU, with no
model downloads. Run on the shipped results, they reproduce the committed `.tex` tables exactly.

```bash
pip install numpy matplotlib pillow pyyaml imageio imageio-ffmpeg
python -m experiments.make_paper_figures
python -m experiments.make_lang_ablation
python -m experiments.make_v4_r3_tables
python -m experiments.make_video_extra
python -m experiments.make_v4_cost_table
python -m experiments.v4_analyze --in 'results/v4_[0-9].jsonl' --out results/v4_summary --fig results/figures/v4_lambda.png
```

| Script | Writes (under `results/`) |
|---|---|
| `make_paper_figures` | `paper/figures/{L1_faithfulness_accuracy, L2_s_knob_tiers, V1_clip_vs_lpips, R1_longchunk_lift, R2_budget_lift}`, `paper/tables/{t_l1_sentiment, t_v1_clips, t_r1_longchunk_lift, t_r2_budget_lift}.tex`, `paper.html` |
| `make_lang_ablation` | `paper/figures/L1_erasure_ablation`, `paper/tables/{t_lang_erasure_ppl, t_lang_ar, t_lang_stream}.tex` |
| `make_v4_r3_tables` | `paper/figures/V4_clip_vs_lpips`, `paper/tables/{t_video_metrics, t_robot_longchunk, t_robot_budget}.tex` |
| `make_video_extra` | `paper/figures/V4_rd_vs_swap`, `paper/tables/{t_video_metrics2, t_video_swap, t_video_window, t_video_stream}.tex` |
| `make_v4_cost_table` | `paper/tables/t_video_selector_cost.tex` |
| `v4_analyze` | `v4_summary.{json,csv}`, `figures/v4_lambda.png` (Algorithm 2's λ sweep) |
| `make_lang_examples`, `make_robot_frames`, `make_frame_sheets` | qualitative examples in `paper/figures/lang_examples/`, `paper/figures/robot_frames/`, `frames/` |

These scripts read per-row metric files (`paper/*metrics*.jsonl`, `*_metrics2_shard*.jsonl`, perplexities)
that come from the GPU metric scripts (`paper_lang_metrics`, `paper_video_metrics`, `video_metrics2`,
`evaluate`); those files are included. `results/paper.html` puts the main figures on one page, and
`results/report_full.html` lets you browse every logged output, video clips included.

## Running on a Slurm cluster

`scripts/` holds the job scripts used for the paper. Submit them from the repository root. They keep
their virtual environments and the Hugging Face cache under `$RD_SCRATCH`, which defaults to `$SCRATCH`
and otherwise to `./.cache` (see `scripts/env.sh`). Add your cluster's account and partition flags on
the command line:

```bash
mkdir -p logs
bash scripts/setup_env.sh                                      # language venv, once
sbatch -A <account> -p <partition> scripts/l1_rd_curve.sbatch   # one array task per s
sbatch -A <account> -p <partition> --array=0-4 \
  --export=ALL,EXP=v4_optimal_s,ARGS="--config external_LTX-Video/configs/ltxv-2b-0.9.8-distilled.yaml --out results/v4.jsonl --video-dir results/video/v4 --n-seeds 3" \
  scripts/video_run.sbatch
sbatch -A <account> -p <partition> --array=0-24 \
  --export=ALL,EXP=r3_robot,ARGS="--exp budget --env lift --ckpt ckpt/lift_cnn.ckpt --update-step 16 --impulse 0.04 --budgets 20;10;7 --out results/robotics/r3b" \
  scripts/robot_run.sbatch
```

`video_run.sbatch` and `robot_run.sbatch` build their environments on first use and shard array jobs
automatically; each video array task writes `<out>_<task>.jsonl`. Slurm splits `--export` values on
commas, so write lists there with `;` (the `--s-list` and `--budgets` options of the video and robot
scripts accept either separator).

| Script | Purpose |
|---|---|
| `setup_env.sh`, `setup_video_env.sh` | create the language and video environments |
| `prep.sbatch` | build `data/sources_all.jsonl` |
| `l1_rd_curve`, `l1c_rd_curve`, `l2_baselines`, `l3_sequential`, `l3b_sequential`, `l4_optimal_s` | language experiments (`.sbatch`; `SOURCES=sources_all.jsonl` selects the paper's sources) |
| `ar_hf.sbatch`, `judge_run.sbatch` | autoregressive rewrite baseline, LLM judge |
| `evaluate.sbatch`, `eval_ppl.sbatch`, `lang_metrics_run.sbatch` | language metrics |
| `video_run.sbatch` | any video experiment (`EXP=<module>`, `ARGS=...`) |
| `metrics2_run.sbatch`, `paper_video_cpu.sbatch` | video metrics |
| `robot_run.sbatch` | any robot experiment (`EXP=r1_pusht_demo` or `EXP=r3_robot`) |
| `fix_smoke.sbatch` | smoke test of the video RD and swap code paths |

## Implementation notes

- **Exact noise levels on distilled LTX-Video.** The distilled model accepts only the timesteps of its
  schedule (7 first-pass steps, then 3 refinement steps at full resolution). `rdvideo/ltx_rd.py` patches
  `prepare_latents` so the source latent is mixed at exactly the requested noise level, while the
  denoising loop runs the schedule steps at or below it. RD at noise level 1 routes to plain
  generation, because LTX rejects conditioning media at timestep 1.
- **Multi-scale refinement.** The vendored `pipeline_ltx_video.py` drops `media_items` before the
  refinement pass. Without that fix, the pass fails the "latents and media_items both provided" assertion.
- **FLUX schedule.** `FluxImg2ImgPipeline`'s `strength` indexes the resolution-shifted schedule (at
  512 px, strength 0.6 starts at noise level 0.75). `FluxRD` therefore mixes at exactly `s` and denoises
  through the generation schedule's points below `s`.
- **Segment-localized field (V3).** Per-segment strengths go through LTX's `ConditioningItem` API, which
  is soft conditioning rather than an exact per-frame noise level.
- **PushT observations.** The released low-dimensional checkpoint reads the first 20 dimensions of the
  keypoint environment's 40-dimensional `obs ∥ mask` output.

## Third-party code

- `external_LTX-Video/`: LTX-Video (Apache 2.0) with the fix described above.
- `rdlang/llada_generate.py`, `rdlang/llada_likelihood.py`: adapted from the LLaDA reference implementation.
- Diffusion Policy is cloned into `external_diffusion_policy/` (see [Robot policy](#robot-policy)).
- Model weights are distributed under their own licenses.



If this work was helpful in your research, please consider citing the paper: 

```
@misc{anand2026justaddnoiserenoisedenoise,
      title={Just Add Noise: Renoise-Denoise is a Universal Primitive for Generative Control}, 
      author={Emile Anand and Sarah Liaw and Richard Hoffmann and Jan van den Brand and Jacob Abernethy},
      year={2026},
      eprint={2612.11776},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2612.11776}, 
}
```




