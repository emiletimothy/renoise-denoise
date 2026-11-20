# V4 — Choosing the renoising strength s\* with Algorithm 2 (video, LTX)

## Setup

- **Model:** LTX-Video 2B 0.9.8 distilled (`ltxv-2b-0.9.8-distilled.yaml`), multi-scale pipeline, no CFG/STG (guidance 1). This is the same RD pipeline as V1.
- **Data:** 15 (source clip, c → c′) pairs from `data/video_pairs.jsonl` (7 source clips) × 3 seeds = **45 clips**, 360 rows, no missing rows.
- **Convention:** s = noise level, y = (1−s)x + s·ε. This equals LTX's σ, so s = 1 − (preservation used in `rd_edit`).
- **Grid:** the distilled model only accepts its own schedule timesteps, so the probe grid is
  s ∈ {0.725, 0.9094, 0.975, 0.9812, 0.9875, 0.9937}. s = 0 (keep the source) is also an option, via Ĵ₀ = 0.
- **Probe:** for each clip, one shared ε. At each s_k there is one single-step call under c′ and one under c, each giving x̂₁. From these,
  g_k = (1−s_k)/s_k³ · ‖x̂₁(y_k,c′) − x̂₁(y_k,c)‖² (Lemma 9) and F̂_k = ‖x̂₁(y_k,c′) − x‖².
  All norms are in the first-pass latent space (249,600 elements).
- **Outputs:** the normal `rd_edit` from every grid point, plus regen (s = 1) and the source (s = 0) as references.
- **Metrics:** CLIP-T (ViT-L/14, mean over 16 frames) to c′ and to c; LPIPS (alex) and pixel MSE against the source. "F actual" is ‖first-pass output latent − x‖², i.e. ℱ in the same space as F̂.
- **λ sweep:** done offline. Nothing logged depends on λ, so Algorithm 2 (Ĵ₀ = 0, F̂₀ = 0, right-endpoint rule) is replayed for 60 log-spaced λ ∈ [1.8e−6, 1.17], with m ∈ {1, 2, no early stop}.

## Sanity checks (max over all 45 clips)

| check | value |
|---|---|
| ε identical across grid points and prompts | 0.0 |
| y_k = (1−s_k)x + s_kε | 0.017 |
| probe y_k = first-pass initial latent in `rd_edit` | 0.031 (bf16) |
| x̂₁ = y − σ·v (hooked velocity), relative | 0.7% |
| clean-latent x across repeated encodes | 0.14 (likely VAE-encode nondeterminism, unconfirmed) |

So "denoise from the probed y_{k\*}" holds: the probe and the real edit start from the same latent.

## 1. Fixed s (mean over 45 clips)

| s | CLIP-T → c′ ↑ | CLIP-T → c ↓ | LPIPS ↓ | pixel MSE ↓ |
|---|---|---|---|---|
| 0 (source) | 0.2265 | 0.2833 | 0.000 | 0.0000 |
| 0.725 | 0.2387 | 0.2748 | 0.270 | 0.0172 |
| 0.9094 | 0.2474 | 0.2667 | 0.332 | 0.0278 |
| 0.975 | 0.2700 | 0.2472 | 0.502 | 0.0591 |
| 0.9812 | 0.2701 | 0.2444 | 0.537 | 0.0687 |
| 0.9875 | 0.2714 | 0.2356 | 0.585 | 0.0826 |
| 0.9937 | **0.2738** | 0.2322 | 0.630 | 0.0966 |
| 1 (regen) | 0.2705 | 0.2244 | 0.670 | 0.1090 |

- Accuracy toward c′ is essentially saturated by s ≈ 0.975, while LPIPS keeps rising (0.50 → 0.63).
- The large accuracy jump is between 0.9094 and 0.975, the coarsest gap in the grid.
- Regen is not the most accurate option. s = 0.9937 beats it on CLIP-T → c′ while staying closer to the source.

## 2. Is F̂ a good proxy for ℱ?

| s | 0.725 | 0.9094 | 0.975 | 0.9812 | 0.9875 | 0.9937 |
|---|---|---|---|---|---|---|
| mean F̂ | 8.13e4 | 1.85e5 | 3.39e5 | 3.69e5 | 4.04e5 | 4.35e5 |
| mean F actual | 8.13e4 | 2.01e5 | 3.89e5 | 4.33e5 | 4.83e5 | 5.29e5 |
| F̂ / F actual | 1.000 | 0.923 | 0.880 | 0.862 | 0.851 | 0.848 |

- F̂ is exact at light noise and underestimates ℱ by up to about 15% at heavy noise. That is the predicted direction: the posterior mean leaves out the spread of p_{c′}.
- Effect: the faithfulness cost of heavy noise is under-counted, so s\* is biased slightly upward.

## 3. λ sweep

### Per-clip s\* (Algorithm 2), no early stop

"vs fixed-s" = CLIP-T → c′ minus the value obtained, at the same mean LPIPS, by randomly mixing the two neighbouring fixed-s settings across clips. That mix is an achievable baseline.

| λ | mean s\* | k\* histogram (k: count) | CLIP-T → c′ | vs fixed-s | CLIP-T → c | LPIPS |
|---|---|---|---|---|---|---|
| ≤ 1.1e−5 | 0.994 | 6:45 | 0.2738 | +0.000 | 0.2322 | 0.630 |
| 6.7e−5 | 0.993 | 5:4, 6:41 | 0.2725 | −0.001 | 0.2327 | 0.628 |
| 1.7e−4 | 0.991 | 3:2, 4:3, 5:10, 6:30 | 0.2724 | −0.000 | 0.2335 | 0.605 |
| 4.1e−4 | 0.985 | 2:1, 3:6, 4:10, 5:9, 6:19 | 0.2718 | +0.001 | 0.2370 | 0.562 |
| 1.0e−3 | 0.970 | 2:7, 3:17, 4:9, 5:6, 6:6 | 0.2699 | +0.000 | 0.2446 | 0.500 |
| 2.5e−3 | 0.918 | 1:2, 2:32, 3:7, 4:3, 6:1 | 0.2596 | **+0.006** | 0.2555 | 0.379 |
| 6.3e−3 | 0.873 | 1:9, 2:36 | 0.2474 | +0.001 | 0.2674 | 0.322 |
| 1.6e−2 | 0.657 | 0:6, 1:32, 2:7 | 0.2415 | +0.004 | 0.2715 | 0.253 |
| 3.9e−2 | 0.387 | 0:21, 1:24 | 0.2365 | +0.003 | 0.2759 | 0.148 |
| 9.6e−2 | 0.129 | 0:37, 1:8 | 0.2284 | −0.000 | 0.2812 | 0.050 |
| ≥ 0.24 | 0.000 | 0:45 | 0.2265 | +0.000 | 0.2833 | 0.000 |

(k = 0 is the source; k = 1…6 are s = 0.725 … 0.9937.)

### Early stopping (m)

- m = 1, m = 2 and no early stop give nearly identical choices.
- m = 1 differs slightly only for λ ≈ 1.7e−4 to 1e−3, and is within ±0.001 CLIP-T there.
- So early stopping costs essentially nothing in quality. Its NFE savings were not measured.

### Global s\* (Definition 6: g and F̂ averaged over clips → one Ĵ curve)

| λ range | s\* | CLIP-T → c′ | LPIPS |
|---|---|---|---|
| ≲ 2e−4 | 0.9937 | 0.2738 | 0.630 |
| ~4e−4 | 0.9875 | 0.2714 | 0.585 |
| ~1e−3 | 0.975 | 0.2700 | 0.502 |
| ~2.5e−3 – 6e−3 | 0.9094 | 0.2474 | 0.332 |
| ~1.6e−2 – 4e−2 | 0.725 | 0.2387 | 0.270 |
| ≳ 0.1 | 0 (source) | 0.2265 | 0.000 |

As λ grows, the global policy steps down through the fixed-s points (light → heavy faithfulness weight). By construction it lies on the fixed-s curve.

![λ sweep](figures/v4_lambda.png)

Left: mean s\* vs λ. Right: CLIP-T → c′ vs LPIPS for the per-clip and global policies, with the fixed-s points.

## Takeaways

1. **λ is a usable dial.** Over λ ≈ 1e−4 to 0.1, s\* moves smoothly from s ≈ 0.99 to keeping the source. The useful range is roughly 1e−3 to 0.1.
2. **Per-clip s\* is at or slightly above the fixed-s frontier.** The gain is +0.001 to +0.006 CLIP-T at matched LPIPS, largest around λ ≈ 2.5e−3. The gains are small and no confidence intervals were computed; there are 45 clips but only 15 distinct pairs.
3. **F̂ underestimates ℱ at heavy noise** (ratio 0.85–0.92 for s ≥ 0.9), as predicted.
4. **On this model, accuracy saturates at s ≈ 0.975**, and regen is not the most accurate option.
5. **Cost:** 2 NFEs per probe point (12 for the full grid). Reusing v′_{k\*} as the first denoising step saves 1.

## Caveats

- The grid is limited to the distilled schedule (s ≥ 0.725), with a large gap between 0 and 0.725 and between 0.9094 and 0.975. The first Ĵ step integrates g₁ over [0, 0.725] with a single right-endpoint value.
- The distilled velocities are not exact marginal velocities (Lemma 9 assumes they are). Accepted for this experiment.
- CLIP-T and LPIPS are proxies for 𝒜 and ℱ. Outputs pass through LTX's upsample-and-refine second pass, while F̂ and F actual are measured on the first pass.

## Files

- Raw rows: `results/v4_[0-4].jsonl`; invariant checks: `results/v4_[0-4]_checks.jsonl`
- Summary: `results/v4_summary.json`, `results/v4_summary.csv`; figure: `results/figures/v4_lambda.png`
- Clips: on Phoenix at `results/video/v4/` (not pulled locally)
- Code: `experiments/v4_optimal_s.py`, `experiments/v4_analyze.py`, `probe_x1` in `rdvideo/ltx_rd.py`
