# results/ layout

Top-level `*.jsonl`/`*.csv`/`*.json` are metric and result tables; `figures/`,
`frames/` and `paper/` hold generated media and the paper bundle.

## video/
- `sources/` — the 7 source clips generated once (`v0_gen_sources`).
- `v1/` — V1 RD curve: one edit per pair across the renoising grid + swap arm.
- `v2/` — V2 sequential streams (incremental prompts; see v2b for the fixed run).
- `v2b/` — V2 rerun with accumulated prompts: RD at sigma 0.975 + regen.
- `v2c/` — V2 rerun, RD only at sigma 0.909.
- `v3/` — V3 temporal noise-field editing (prefix kept, suffix edited).
- `v4/` — V4 main run: 15 pairs, renoising-strength grid + regen + selector probes.
- `v4e/` — earlier V4 run on 9 of the 15 pairs (superseded by v4).
- `v4n/` — V4 near-field run: the 9 small-edit pairs.
- `v4_smoke/` — V4 smoke run (1 pair).
- `v5swap/` — V5 conditioning-swap baseline on the 15 main pairs (fixed swap).
- `v5swapn/` — V5 conditioning-swap baseline on the 9 near-field pairs.
- `fix_smoke/` — RD/swap correctness smoke outputs (sigma alignment, identity, trajectory).

## image/
Image runs write here: `i1/` (`src/`, `out/`, `swap/`) from `experiments.i1_rd_curve`, with rows in
top-level `i1*.jsonl`, and `i1_edit/` from `experiments.i1_edit`.

## robotics/
- `r1/` — pre-fix r1 demos/sweeps (PushT/BlockPush/Lift RD demos; kept for history).
- `r2/` — corrected-protocol r2 cells: `<env>_<disturb>_seed<S>__imp<I>/` per-episode dirs.
- `r3/`, `r3b/` — r3 compute-budget and long-open-loop grids (+ rerun).
- `r3b_vid/` — r3 rerun with rollout videos.
- `r3_smoke1/`, `r3_smoke2/`, `r3b_smoke/` — r3 smoke/debug runs.
- `smoke_r2/`, `smoke_r2b/`, `smoke_r2c/` — r2 protocol smokes.

## language/
- `rd_sweep_uniform/` — canonical uniform-erasure RD sweep (paper tables), `l1v_s*`;
  `perplexity/` holds the Qwen2.5-0.5B PPL metrics/summaries.
- `rd_sweep_uniform_rerun/` — separate uniform-erasure run, `l1_s*` (not in paper tables).
- `rd_sweep_confidence/` — confidence-ranked erasure sweep, `l1c_*`.
- `ar_rewrite_single_edit/` — AR rewrite baseline for the single-edit task, `l1_ar*`.
- `streams/v1_rd_s0.5_old_regen/` — first streams run; regen arm is the collapsed one.
- `streams/rd_s0.3_0.5_0.7/` — streams rerun with renoising 0.3/0.5/0.7 arms.
- `streams/regen_fixed/` — corrected regen arm for the streams task.
- `streams/ar_rewrite/` — AR sequential-update baseline, `l3_ar`.
- `judge_dropped/` — LLM-judge outputs dropped from the paper.
